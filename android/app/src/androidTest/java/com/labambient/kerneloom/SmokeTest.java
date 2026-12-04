package com.labambient.kerneloom;

import static org.junit.Assert.*;

import android.content.Context;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.File;
import org.json.*;
import org.junit.Test;
import org.junit.runner.RunWith;

@RunWith(AndroidJUnit4.class)
public class SmokeTest {
  @Test
  public void nativeModelsAndBinaryBundleExecute() throws Exception {
    Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
    String exported = InstrumentationRegistry.getArguments().getString("additionalTestOutputDir");
    File output =
        exported == null
            ? new File(context.getFilesDir(), "instrumentation-" + System.nanoTime())
            : new File(exported, "kerneloom");
    JSONObject result = new BenchRunner(context, output, s -> {}).run(true, 0);
    assertEquals(
        result.getString("bundle_sha256"),
        BenchRunner.hash(
            java.nio.file.Files.readAllBytes(new File(output, "manifest.json").toPath())));
    assertTrue(result.getBoolean("complete"));
    assertTrue(result.getBoolean("smoke_only"));
    JSONArray cases = result.getJSONArray("cases");
    assertTrue(cases.length() >= 3);
    for (int i = 0; i < cases.length(); i++) {
      JSONObject c = cases.getJSONObject(i);
      if (!c.getString("build_status").equals("ready")) continue;
      if (c.getString("status").equals("incompatible")) {
        // A rejected optimization is evidence, not an accepted deployment. FP32 must conform.
        assertFalse(c.toString(), c.getString("id").endsWith("fp32"));
        assertTrue(c.toString(), c.getString("error").contains("Host output parity failed"));
        assertTrue(
            c.toString(),
            c.getJSONObject("validation").getInt("host_tolerance_mismatches")
                    + c.getJSONObject("test").getInt("host_tolerance_mismatches")
                > 0);
        assertEquals(c.toString(), 0, c.getJSONArray("rounds").length());
        android.util.Log.w("KerneloomConformance", "Rejected candidate: " + c.toString());
        continue;
      }
      assertEquals(c.toString(), "ok", c.getString("status"));
      for (String split : new String[] {"validation", "test"}) {
        assertEquals(c.toString(), 0, c.getJSONObject(split).getInt("host_tolerance_mismatches"));
      }
      assertTrue(c.getJSONArray("rounds").getJSONObject(0).getJSONArray("samples_ms").length() > 0);
    }
  }
}
