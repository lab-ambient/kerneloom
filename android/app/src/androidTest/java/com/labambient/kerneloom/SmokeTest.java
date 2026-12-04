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
    JSONObject result =
        new BenchRunner(
                context,
                new File(context.getFilesDir(), "instrumentation-" + System.nanoTime()),
                s -> {})
            .run(true, 0);
    assertTrue(result.getBoolean("complete"));
    assertTrue(result.getBoolean("smoke_only"));
    JSONArray cases = result.getJSONArray("cases");
    assertTrue(cases.length() >= 3);
    for (int i = 0; i < cases.length(); i++) {
      JSONObject c = cases.getJSONObject(i);
      if (!c.getString("build_status").equals("ready")) continue;
      assertEquals(c.toString(), "ok", c.getString("status"));
      for (String split : new String[] {"validation", "test"}) {
        assertEquals(c.toString(), 0, c.getJSONObject(split).getInt("host_tolerance_mismatches"));
      }
      assertTrue(c.getJSONArray("rounds").getJSONObject(0).getJSONArray("samples_ms").length() > 0);
    }
  }
}
