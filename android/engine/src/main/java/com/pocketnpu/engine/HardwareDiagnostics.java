package com.pocketnpu.engine;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Debug;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Real device hardware, RAM, thermal, battery, CPU frequency/utilization, and accelerator reporter.
 * Never simulates GPU/NPU usage or fabricates metrics.
 */
public final class HardwareDiagnostics {
    public static final class LiveSample {
        public final double cpuUtilPercent;
        public final int[] coreFreqMhz;
        public final long ramTotalMiB;
        public final long ramAvailMiB;
        public final long processPssMiB;
        public final long nativeHeapMiB;
        public final int batteryPercent;
        public final int batteryMv;
        public final double batteryTempC;
        public final boolean charging;

        LiveSample(
            double cpuUtilPercent, int[] coreFreqMhz, long ramTotalMiB, long ramAvailMiB,
            long processPssMiB, long nativeHeapMiB, int batteryPercent, int batteryMv,
            double batteryTempC, boolean charging
        ) {
            this.cpuUtilPercent = cpuUtilPercent;
            this.coreFreqMhz = coreFreqMhz;
            this.ramTotalMiB = ramTotalMiB;
            this.ramAvailMiB = ramAvailMiB;
            this.processPssMiB = processPssMiB;
            this.nativeHeapMiB = nativeHeapMiB;
            this.batteryPercent = batteryPercent;
            this.batteryMv = batteryMv;
            this.batteryTempC = batteryTempC;
            this.charging = charging;
        }
    }

    public final String deviceModel;
    public final String socModel;
    public final String arch;
    public final String androidRelease;
    public final int logicalCores;
    public final boolean hasNeon;
    public final boolean hasDotProd;
    public final List<String> clusterSummaries;
    public final long totalRamMiB;
    public final long availableRamMiB;
    public final long zramTotalMiB;
    public final long safeModelBudgetMiB;
    public final boolean vulkanAvailable;
    public final String vulkanDeviceName;
    public final boolean openClAvailable;
    public final boolean npuAvailable;
    public final String gpuStatusReason;
    public final String npuStatusReason;
    public final double maxZoneTempC;
    public final String rawText;
    public final String rawJson;

    private HardwareDiagnostics(
        String deviceModel, String socModel, String arch, String androidRelease,
        int logicalCores, boolean hasNeon, boolean hasDotProd, List<String> clusterSummaries,
        long totalRamMiB, long availableRamMiB, long zramTotalMiB, long safeModelBudgetMiB,
        boolean vulkanAvailable, String vulkanDeviceName, boolean openClAvailable,
        boolean npuAvailable, String gpuStatusReason, String npuStatusReason,
        double maxZoneTempC, String rawText, String rawJson
    ) {
        this.deviceModel = deviceModel;
        this.socModel = socModel;
        this.arch = arch;
        this.androidRelease = androidRelease;
        this.logicalCores = logicalCores;
        this.hasNeon = hasNeon;
        this.hasDotProd = hasDotProd;
        this.clusterSummaries = Collections.unmodifiableList(clusterSummaries);
        this.totalRamMiB = totalRamMiB;
        this.availableRamMiB = availableRamMiB;
        this.zramTotalMiB = zramTotalMiB;
        this.safeModelBudgetMiB = safeModelBudgetMiB;
        this.vulkanAvailable = vulkanAvailable;
        this.vulkanDeviceName = vulkanDeviceName;
        this.openClAvailable = openClAvailable;
        this.npuAvailable = npuAvailable;
        this.gpuStatusReason = gpuStatusReason;
        this.npuStatusReason = npuStatusReason;
        this.maxZoneTempC = maxZoneTempC;
        this.rawText = rawText;
        this.rawJson = rawJson;
    }

    public static HardwareDiagnostics fromNativeBundle(String rawBundleJson) {
        try {
            JSONObject root = new JSONObject(rawBundleJson);
            String text = root.optString("text", "");
            JSONObject p = root.optJSONObject("profile");
            if (p == null) p = root;

            JSONObject sys = p.optJSONObject("system");
            if (sys == null) sys = new JSONObject();
            JSONObject cpu = p.optJSONObject("cpu");
            if (cpu == null) cpu = new JSONObject();
            JSONObject isa = cpu.optJSONObject("isa");
            if (isa == null) isa = new JSONObject();
            JSONObject mem = p.optJSONObject("memory");
            if (mem == null) mem = new JSONObject();
            JSONObject accel = p.optJSONObject("accel");
            if (accel == null) accel = new JSONObject();
            JSONObject thermal = p.optJSONObject("thermal");
            if (thermal == null) thermal = new JSONObject();

            ArrayList<String> clusters = new ArrayList<>();
            JSONArray clsArr = cpu.optJSONArray("clusters");
            if (clsArr != null) {
                for (int i = 0; i < clsArr.length(); i++) {
                    JSONObject c = clsArr.optJSONObject(i);
                    if (c == null) continue;
                    String uarch = c.optString("microarch", "ARMv8");
                    String role = c.optString("role", "");
                    long khz = c.optLong("max_freq_khz", 0);
                    JSONArray ids = c.optJSONArray("core_ids");
                    int nCores = ids == null ? 0 : ids.length();
                    clusters.add(nCores + "x " + uarch + " (" + role + (khz > 0 ? ", " + (khz / 1000) + " MHz" : "") + ")");
                }
            }

            boolean vk = accel.optBoolean("vulkan_available", false);
            JSONObject vkDev = accel.optJSONObject("vulkan_device");
            String vkName = vkDev == null ? "" : vkDev.optString("device_name", "");
            String vkType = vkDev == null ? "" : vkDev.optString("device_type", "");
            long vkVramMiB = vkDev == null ? 0L : vkDev.optLong("device_local_bytes", 0L) / (1024L * 1024L);
            boolean vkEligible = vkDev != null && vkDev.optBoolean("prefill_eligible", false);
            boolean qnnDsp = accel.optBoolean("qnn_dsp_loadable", false);
            boolean qnnHtp = accel.optBoolean("qnn_htp_loadable", false);
            boolean npu = qnnDsp || qnnHtp;

            String gpuReason;
            if (!vk) {
                gpuReason = "Vulkan compute unavailable";
            } else {
                StringBuilder gs = new StringBuilder(vkName.isEmpty() ? "Vulkan device" : vkName);
                if (!vkType.isEmpty()) gs.append(" [").append(vkType).append("]");
                if (vkVramMiB > 0) gs.append(" · ").append(vkVramMiB).append(" MiB local");
                gs.append(vkEligible
                    ? " · Prefill-eligible (CPU used when faster/safer)"
                    : " · Prefill offload gated off (verify via Vulkan bench)");
                gpuReason = gs.toString();
            }
            String npuReason = npu
                ? "Qualcomm QNN runtime accessible"
                : "Unsupported / inaccessible without vendor QNN/HTP HAL libraries";

            double maxC = Double.NaN;
            JSONArray zones = thermal.optJSONArray("zones");
            if (zones != null) {
                for (int i = 0; i < zones.length(); i++) {
                    JSONObject z = zones.optJSONObject(i);
                    if (z == null) continue;
                    double c = z.optLong("temp_millicelsius", 0) / 1000.0;
                    if (c > 0 && c < 120 && (Double.isNaN(maxC) || c > maxC)) maxC = c;
                }
            }

            return new HardwareDiagnostics(
                sys.optString("device_model", Build.MODEL),
                sys.optString("soc_model", Build.HARDWARE),
                cpu.optString("arch", "aarch64"),
                sys.optString("android_release", Build.VERSION.RELEASE),
                cpu.optInt("logical_cores", Runtime.getRuntime().availableProcessors()),
                isa.optBoolean("neon", false),
                isa.optBoolean("dotprod", false),
                clusters,
                mem.optLong("total_kib", 0) / 1024L,
                mem.optLong("available_kib", 0) / 1024L,
                mem.optLong("swap_total_kib", 0) / 1024L,
                mem.optLong("safe_model_budget_kib", 0) / 1024L,
                vk,
                vkName,
                accel.optBoolean("opencl_available", false),
                npu,
                gpuReason,
                npuReason,
                maxC,
                text,
                rawBundleJson
            );
        } catch (Exception e) {
            return new HardwareDiagnostics(
                Build.MODEL, Build.HARDWARE, "aarch64", Build.VERSION.RELEASE,
                Runtime.getRuntime().availableProcessors(), true, false,
                Collections.emptyList(), 0, 0, 0, 0, false, "", false, false,
                "Hardware report parse error: " + e.getMessage(), "Unavailable",
                Double.NaN, rawBundleJson, rawBundleJson
            );
        }
    }

    public static final class CpuStatCursor {
        long prevTotal = -1;
        long prevIdle = -1;

        public synchronized double samplePercent() {
            try (BufferedReader br = new BufferedReader(new FileReader("/proc/stat"))) {
                String line = br.readLine();
                if (line != null && line.startsWith("cpu ")) {
                    String[] parts = line.trim().split("\\s+");
                    long total = 0;
                    for (int i = 1; i < parts.length; i++) total += Long.parseLong(parts[i]);
                    long idle = (parts.length > 4 ? Long.parseLong(parts[4]) : 0)
                        + (parts.length > 5 ? Long.parseLong(parts[5]) : 0);
                    double pct = -1.0;
                    if (prevTotal >= 0 && total > prevTotal) {
                        long dt = total - prevTotal;
                        long di = Math.max(0L, idle - prevIdle);
                        pct = Math.max(0.0, Math.min(100.0, 100.0 * (dt - di) / (double) dt));
                    }
                    prevTotal = total;
                    prevIdle = idle;
                    return pct;
                }
            } catch (Exception ignored) {
                // Restricted /proc/stat on hardened SELinux kernels returns -1 honestly.
            }
            return -1.0;
        }
    }

    public static LiveSample sampleLive(Context ctx, int coreCount, CpuStatCursor cpuCursor) {
        double cpuPct = cpuCursor == null ? -1.0 : cpuCursor.samplePercent();
        int n = Math.max(1, Math.min(coreCount, 16));
        int[] freqs = new int[n];
        for (int i = 0; i < n; i++) {
            freqs[i] = readSysInt("/sys/devices/system/cpu/cpu" + i + "/cpufreq/scaling_cur_freq") / 1000;
        }

        ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        long ramTotal = 0;
        long ramAvail = 0;
        if (am != null) {
            am.getMemoryInfo(mi);
            ramTotal = mi.totalMem / (1024L * 1024L);
            ramAvail = mi.availMem / (1024L * 1024L);
        }

        Debug.MemoryInfo dmi = new Debug.MemoryInfo();
        Debug.getMemoryInfo(dmi);
        long pssMiB = dmi.getTotalPss() / 1024L;
        long nativeMiB = Debug.getNativeHeapAllocatedSize() / (1024L * 1024L);

        Intent bat = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        int pct = -1;
        int mv = 0;
        double tempC = Double.NaN;
        boolean charging = false;
        if (bat != null) {
            int level = bat.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
            int scale = bat.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
            if (level >= 0 && scale > 0) pct = (level * 100) / scale;
            mv = bat.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0);
            int t10 = bat.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE);
            if (t10 != Integer.MIN_VALUE) tempC = t10 / 10.0;
            int plugged = bat.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0);
            charging = plugged != 0;
        }
        return new LiveSample(cpuPct, freqs, ramTotal, ramAvail, pssMiB, nativeMiB, pct, mv, tempC, charging);
    }

    private static int readSysInt(String path) {
        try (BufferedReader br = new BufferedReader(new FileReader(path))) {
            String s = br.readLine();
            return s == null ? 0 : Integer.parseInt(s.trim());
        } catch (Exception ignored) {
            return 0;
        }
    }
}
