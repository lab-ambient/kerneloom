package com.labambient.kerneloom;

import ai.onnxruntime.*;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Debug;
import android.os.PowerManager;
import android.os.SystemClock;
import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;
import java.util.function.Consumer;
import org.json.*;

/** Fixed-graph CPU benchmark. ORT JNI executes native kernels; no Python on-device. */
public final class BenchRunner {
  private static final class NumericalMismatch extends IOException {
    NumericalMismatch(String message) {
      super(message);
    }
  }

  private final Context context;
  private final Consumer<String> progress;
  private final File out;
  private final JSONObject report = new JSONObject();
  private final JSONArray results = new JSONArray();

  public BenchRunner(Context context, File out, Consumer<String> progress) {
    this.context = context;
    this.out = out;
    this.progress = progress;
  }

  static String hash(byte[] bytes) throws Exception {
    StringBuilder b = new StringBuilder();
    for (byte v : MessageDigest.getInstance("SHA-256").digest(bytes))
      b.append(String.format("%02x", v & 255));
    return b.toString();
  }

  private byte[] asset(String path) throws Exception {
    if (path.startsWith("/")
        || path.contains("\\")
        || Arrays.asList(path.split("/", -1)).stream()
            .anyMatch(s -> s.isEmpty() || s.equals(".") || s.equals("..")))
      throw new IOException("Invalid asset path");
    try (InputStream in = context.getAssets().open(path);
        ByteArrayOutputStream b = new ByteArrayOutputStream()) {
      byte[] block = new byte[65536];
      int n;
      while ((n = in.read(block)) != -1) {
        if (b.size() + n > 512L * 1024 * 1024) throw new IOException("Asset too large");
        b.write(block, 0, n);
      }
      return b.toByteArray();
    }
  }

  private byte[] checked(String path, JSONObject manifest) throws Exception {
    byte[] bytes = asset(path);
    if (!hash(bytes).equals(manifest.getJSONObject("files").getString(path)))
      throw new IOException("Checksum mismatch: " + path);
    return bytes;
  }

  private float[] floats(String path, JSONObject manifest, int count) throws Exception {
    byte[] bytes = checked(path, manifest);
    if (bytes.length != (long) count * 4) throw new IOException("Tensor byte count mismatch");
    float[] a = new float[count];
    ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(a);
    for (float v : a) if (!Float.isFinite(v)) throw new IOException("Non-finite data");
    return a;
  }

  private JSONObject telemetry() throws Exception {
    JSONObject o = new JSONObject();
    o.put("elapsed_ms", SystemClock.elapsedRealtime());
    o.put("pss_kib", Debug.getPss());
    o.put("native_heap_allocated_bytes", Debug.getNativeHeapAllocatedSize());
    o.put(
        "thermal_status",
        Build.VERSION.SDK_INT >= 29
            ? ((PowerManager) context.getSystemService(Context.POWER_SERVICE))
                .getCurrentThermalStatus()
            : JSONObject.NULL);
    Intent b = context.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
    if (b != null) {
      o.put("battery_temperature_deci_c", b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1));
      o.put("plugged", b.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1));
      o.put("battery_level", b.getIntExtra(BatteryManager.EXTRA_LEVEL, -1));
    }
    // This is the PROCESS lifetime high-water mark, not isolated model peak memory.
    try (BufferedReader r = new BufferedReader(new FileReader("/proc/self/status"))) {
      String l;
      while ((l = r.readLine()) != null)
        if (l.startsWith("VmHWM:")) o.put("process_lifetime_vmhwm", l.substring(6).trim());
    } catch (IOException e) {
      o.put("process_lifetime_vmhwm", JSONObject.NULL);
    }
    return o;
  }

  private void save(String name, JSONObject value) throws Exception {
    saveBytes(name, value.toString(2).getBytes(StandardCharsets.UTF_8));
  }

  private void saveBytes(String name, byte[] bytes) throws Exception {
    File tmp = new File(out, name + ".tmp");
    try (FileOutputStream s = new FileOutputStream(tmp)) {
      s.write(bytes);
      s.getFD().sync();
    }
    if (!tmp.renameTo(new File(out, name))) throw new IOException("Cannot commit report");
  }

  private static void cancelled() throws InterruptedException {
    if (Thread.currentThread().isInterrupted()) throw new InterruptedException("Cancelled");
  }

  public JSONObject run(boolean smoke, int sustainedSeconds) throws Exception {
    if (sustainedSeconds < 0 || sustainedSeconds > 1800)
      throw new IllegalArgumentException("Sustained duration must be 0..1800 seconds");
    if (!out.mkdir()) throw new IOException("Output already exists or parent unavailable");
    byte[] manifestBytes = asset("manifest.json");
    JSONObject m = new JSONObject(new String(manifestBytes, StandardCharsets.UTF_8));
    if (m.getInt("version") != 1) throw new IOException("Unsupported bundle version");
    JSONObject protocol = m.getJSONObject("protocol");
    report
        .put("version", 1)
        .put("kind", "android_cpu")
        .put("bundle_sha256", hash(manifestBytes))
        .put("smoke_only", smoke || m.getBoolean("smoke_only"))
        .put("ort_version", OrtEnvironment.getEnvironment().getVersion())
        .put("manufacturer", Build.MANUFACTURER)
        .put("model", Build.MODEL)
        .put("fingerprint", Build.FINGERPRINT)
        .put("sdk_int", Build.VERSION.SDK_INT)
        .put("abis", new JSONArray(Arrays.asList(Build.SUPPORTED_ABIS)))
        .put(
            "emulator",
            Build.FINGERPRINT.contains("generic")
                || Build.MODEL.contains("sdk_gphone")
                || Build.HARDWARE.contains("ranchu"))
        .put("provider", "CPUExecutionProvider")
        .put("cases", results)
        .put("complete", false)
        .put("timing_scope", protocol.getString("timing_scope"))
        .put(
            "memory_scope",
            "Application process including bundle arrays; sampled PSS/native heap, lifetime VmHWM,"
                + " not isolated per-model peak")
        .put("energy_j", JSONObject.NULL)
        .put("energy_unavailable_reason", "No calibrated power instrument integrated")
        .put("initial_telemetry", telemetry());
    saveBytes("manifest.json", manifestBytes);
    save("results.json", report);
    JSONArray cases = m.getJSONArray("cases");
    int rounds = smoke ? 1 : protocol.getInt("rounds");
    int warmup = smoke ? 2 : protocol.getInt("warmup"),
        repeats = smoke ? 5 : protocol.getInt("repeats");
    List<JSONObject> active = new ArrayList<>();
    for (int i = 0; i < cases.length(); i++) {
      JSONObject c = cases.getJSONObject(i), r = new JSONObject();
      r.put("id", c.getString("id"))
          .put("rounds", new JSONArray())
          .put("status", c.getString("status"))
          .put("build_status", c.getString("status"));
      results.put(r);
      if (!c.getString("status").equals("ready")) {
        r.put("error", c.optString("error"));
        continue;
      }
      active.add(c);
      r.put("status", "pending");
    }
    // New session per arm/round, only one native model resident. Same order shuffle seed for all
    // runs.
    Random random = new Random(protocol.getLong("seed"));
    for (int round = 0; round < rounds; round++) {
      Collections.shuffle(active, random);
      for (JSONObject c : active) {
        cancelled();
        JSONObject r = find(c.getString("id"));
        if (r.optString("status").equals("failed") || r.optString("status").equals("incompatible"))
          continue;
        progress.accept("Round " + (round + 1) + "/" + rounds + " · " + c.getString("id"));
        try {
          measure(m, c, r, round, warmup, repeats, smoke, round == 0 ? sustainedSeconds : 0);
          r.put("status", "ok");
        } catch (NumericalMismatch e) {
          r.put("status", "incompatible").put("error", e.getMessage());
          progress.accept("Excluded incompatible candidate: " + c.getString("id"));
        } catch (InterruptedException e) {
          throw e;
        } catch (Exception e) {
          r.put("status", "failed")
              .put("error", e.getClass().getSimpleName() + ": " + e.getMessage());
        }
        save("results.json", report);
      }
    }
    report.put("complete", true).put("final_telemetry", telemetry());
    save("results.json", report);
    progress.accept("Finished. Export the report archive to analyze all comparisons.");
    return report;
  }

  private JSONObject find(String id) throws Exception {
    for (int i = 0; i < results.length(); i++)
      if (results.getJSONObject(i).getString("id").equals(id)) return results.getJSONObject(i);
    throw new IOException("Unknown result ID");
  }

  private void measure(
      JSONObject m,
      JSONObject c,
      JSONObject r,
      int round,
      int warmup,
      int repeats,
      boolean smoke,
      int sustainedSeconds)
      throws Exception {
    JSONArray js = c.getJSONArray("shape");
    long[] shape = new long[js.length()];
    long elements = 1;
    for (int i = 0; i < shape.length; i++) {
      shape[i] = js.getLong(i);
      if (shape[i] < 1 || shape[i] > 1048576) throw new IOException("Invalid shape");
      elements = Math.multiplyExact(elements, shape[i]);
    }
    if (shape.length == 0 || shape[0] != 1 || elements > 1048576)
      throw new IOException("Unbounded shape");
    int size = (int) elements, classes = c.getInt("classes");
    if (classes < 2 || classes > 1024) throw new IOException("Invalid classes");
    byte[] model = checked(c.getString("model"), m);
    JSONObject valid = m.getJSONObject("data").getJSONObject("validation");
    int count = valid.getInt("count");
    if (count < 1 || count > 10000) throw new IOException("Invalid data count");
    float[] x = floats(valid.getString("file"), m, Math.multiplyExact(count, size));
    FloatBuffer buffer =
        ByteBuffer.allocateDirect(size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
    try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
      options.setIntraOpNumThreads(1);
      options.setInterOpNumThreads(1);
      options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
      options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
      long load = System.nanoTime();
      try (OrtSession session = OrtEnvironment.getEnvironment().createSession(model, options);
          OnnxTensor tensor =
              OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), buffer, shape)) {
        double loadMs = (System.nanoTime() - load) / 1e6;
        if (session.getInputNames().size() != 1
            || session.getOutputNames().size() != 1
            || !session.getInputNames().contains(c.getString("input"))
            || !session.getOutputNames().contains(c.getString("output")))
          throw new IOException("Binding mismatch");
        Map<String, OnnxTensor> feed = Collections.singletonMap(c.getString("input"), tensor);
        if (round == 0) {
          r.put("validation", evaluate(m, c, session, feed, buffer, size, "validation", smoke));
          r.put("test", evaluate(m, c, session, feed, buffer, size, "test", smoke));
          for (String split : new String[] {"validation", "test"}) {
            if (r.getJSONObject(split).getInt("host_tolerance_mismatches") > 0) {
              throw new NumericalMismatch(
                  "Host output parity failed at atol=rtol=0.001; candidate excluded from deployment"
                      + " selection. See retained validation/test diagnostics.");
            }
          }
        }
        JSONObject before = telemetry();
        JSONArray samples = new JSONArray();
        for (int i = -warmup; i < repeats; i++) {
          cancelled();
          buffer.clear();
          buffer.put(x, (Math.max(i, 0) % count) * size, size);
          buffer.rewind();
          long start = System.nanoTime();
          try (OrtSession.Result ignored = session.run(feed)) {
            /* Output allocation and disposal are included. */
          }
          if (i >= 0) samples.put((System.nanoTime() - start) / 1e6);
        }
        JSONObject rr =
            new JSONObject()
                .put("index", round)
                .put("load_ms", loadMs)
                .put("samples_ms", samples)
                .put("before", before)
                .put("after", telemetry());
        r.getJSONArray("rounds").put(rr);
        if (sustainedSeconds > 0) {
          JSONArray trace = new JSONArray();
          long end = System.nanoTime() + sustainedSeconds * 1000000000L;
          int index = 0;
          while (System.nanoTime() < end) {
            cancelled();
            long start = System.nanoTime();
            int calls = 0;
            while (calls < 1000 && System.nanoTime() < end) {
              buffer.clear();
              buffer.put(x, (index++ % count) * size, size);
              buffer.rewind();
              try (OrtSession.Result ignored = session.run(feed)) {}
              calls++;
            }
            trace.put(
                new JSONObject()
                    .put("calls", calls)
                    .put("wall_ms", (System.nanoTime() - start) / 1e6)
                    .put("telemetry", telemetry()));
          }
          r.put("sustained", trace)
              .put(
                  "sustained_scope",
                  "Saturated replay per candidate, includes input copies and telemetry; not natural"
                      + " sensor cadence or battery experiment");
        }
      }
    }
  }

  private JSONObject evaluate(
      JSONObject m,
      JSONObject c,
      OrtSession session,
      Map<String, OnnxTensor> feed,
      FloatBuffer buffer,
      int size,
      String split,
      boolean smoke)
      throws Exception {
    JSONObject d = m.getJSONObject("data").getJSONObject(split);
    int total = d.getInt("count"), classes = c.getInt("classes");
    if (total < 1 || total > 10000) throw new IOException("Invalid count");
    float[] x = floats(d.getString("file"), m, Math.multiplyExact(total, size));
    float[] expected =
        floats(c.getString(split + "_expected"), m, Math.multiplyExact(total, classes));
    int count = smoke ? Math.min(total, 8) : total;
    JSONArray predictions = new JSONArray();
    double maxAbs = 0;
    int mismatches = 0;
    for (int i = 0; i < count; i++) {
      cancelled();
      buffer.clear();
      buffer.put(x, i * size, size);
      buffer.rewind();
      try (OrtSession.Result result = session.run(feed)) {
        float[][] value = (float[][]) result.get(0).getValue();
        if (value.length != 1 || value[0].length != classes)
          throw new IOException("Output shape mismatch");
        int best = 0;
        for (int k = 0; k < classes; k++) {
          float v = value[0][k];
          if (!Float.isFinite(v)) throw new IOException("Non-finite output");
          double diff = Math.abs(v - expected[i * classes + k]);
          maxAbs = Math.max(maxAbs, diff);
          if (diff > 1e-3 + 1e-3 * Math.abs(expected[i * classes + k])) mismatches++;
          if (v > value[0][best]) best = k;
        }
        predictions.put(best);
      }
    }
    return new JSONObject()
        .put("count", count)
        .put("predictions", predictions)
        .put("host_max_abs_error", maxAbs)
        .put("host_tolerance_mismatches", mismatches)
        .put("host_atol", 0.001)
        .put("host_rtol", 0.001);
  }
}
