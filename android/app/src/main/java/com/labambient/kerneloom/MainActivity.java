package com.labambient.kerneloom;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Typeface;
import android.os.Bundle;
import android.view.WindowManager;
import android.widget.*;
import java.io.*;
import java.util.concurrent.*;
import java.util.zip.*;

public class MainActivity extends Activity {
  private TextView status;
  private File resultDir;
  private Future<?> job;
  private final ExecutorService executor = Executors.newSingleThreadExecutor();

  @Override
  public void onCreate(Bundle saved) {
    super.onCreate(saved);
    getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    LinearLayout layout = new LinearLayout(this);
    layout.setOrientation(LinearLayout.VERTICAL);
    layout.setPadding(40, 64, 40, 32);
    TextView title = new TextView(this);
    title.setText("Kerneloom / Device Bench");
    title.setTextSize(25);
    layout.addView(title);
    TextView note = new TextView(this);
    note.setText(
        "CPU · native ONNX Runtime 1.23.2\n"
            + "Keep this app visible. Model quality and failed arms are retained. No energy or NPU"
            + " claims.\n\n"
            + "Full comparison may take several minutes. Long replay runs 60 seconds per candidate;"
            + " it is a saturated-load diagnostic.\n");
    layout.addView(note);
    add(layout, "Quick installation check", () -> start(true, 0));
    add(layout, "Run full comparison", () -> start(false, 0));
    add(layout, "Full comparison + sustained replay", () -> start(false, 60));
    add(
        layout,
        "Stop",
        () -> {
          if (job != null) job.cancel(true);
        });
    add(layout, "Export latest report ZIP", this::export);
    status = new TextView(this);
    status.setTypeface(Typeface.MONOSPACE);
    status.setText("Ready. The benchmark uses the frozen dataset bundled with this APK.");
    layout.addView(status);
    ScrollView scroll = new ScrollView(this);
    scroll.addView(layout);
    setContentView(scroll);
  }

  private void add(LinearLayout layout, String text, Runnable action) {
    Button b = new Button(this);
    b.setText(text);
    b.setOnClickListener(v -> action.run());
    layout.addView(b);
  }

  private void start(boolean smoke, int seconds) {
    if (job != null && !job.isDone()) {
      status.setText("A comparison is already running.");
      return;
    }
    resultDir = new File(getFilesDir(), "run-" + System.currentTimeMillis());
    job =
        executor.submit(
            () -> {
              try {
                new BenchRunner(this, resultDir, s -> runOnUiThread(() -> status.setText(s)))
                    .run(smoke, seconds);
              } catch (Exception e) {
                runOnUiThread(
                    () ->
                        status.setText(
                            "Stopped: " + e.getMessage() + ". Partial records are retained."));
              }
            });
  }

  private void export() {
    if (resultDir == null || (job != null && !job.isDone())) {
      status.setText("Finish or stop the run before exporting.");
      return;
    }
    Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
    intent.setType("application/zip");
    intent.addCategory(Intent.CATEGORY_OPENABLE);
    intent.putExtra(Intent.EXTRA_TITLE, "kerneloom-" + resultDir.getName() + ".zip");
    startActivityForResult(intent, 42);
  }

  @Override
  protected void onActivityResult(int request, int result, Intent data) {
    super.onActivityResult(request, result, data);
    if (request != 42 || result != RESULT_OK || data == null || data.getData() == null) return;
    try (ZipOutputStream zip =
        new ZipOutputStream(getContentResolver().openOutputStream(data.getData()))) {
      File[] files = resultDir.listFiles();
      if (files == null) throw new IOException("No result files");
      for (File f : files) {
        if (f.getName().endsWith(".tmp")) continue;
        zip.putNextEntry(new ZipEntry(f.getName()));
        try (FileInputStream input = new FileInputStream(f)) {
          byte[] block = new byte[65536];
          int n;
          while ((n = input.read(block)) != -1) zip.write(block, 0, n);
        }
        zip.closeEntry();
      }
      status.setText("Report exported.");
    } catch (Exception e) {
      status.setText("Export failed: " + e.getMessage());
    }
  }

  @Override
  protected void onDestroy() {
    if (job != null) job.cancel(true);
    executor.shutdownNow();
    super.onDestroy();
  }
}
