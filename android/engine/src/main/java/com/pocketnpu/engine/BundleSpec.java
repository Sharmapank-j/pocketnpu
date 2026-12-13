package com.pocketnpu.engine;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Complete immutable multi-component bundle configuration passed to {@link PocketNpuEngine}. */
public final class BundleSpec {
    public final String id;
    public final String displayName;
    public final List<BundleSource> sources;
    public final OperatingProfile profile;
    public final MtpPolicy mtpPolicy;
    public final String cacheDir;
    public final String kvOverride;
    public final int contextLenOverride;
    public final boolean allowRemoteStreaming;
    public final boolean discoverSiblings;

    public BundleSpec(
        String id,
        String displayName,
        List<BundleSource> sources,
        OperatingProfile profile,
        MtpPolicy mtpPolicy,
        String cacheDir,
        String kvOverride,
        int contextLenOverride,
        boolean allowRemoteStreaming,
        boolean discoverSiblings
    ) {
        this.id = id == null ? "" : id;
        this.displayName = displayName == null || displayName.isEmpty() ? "Model Bundle" : displayName;
        this.sources = Collections.unmodifiableList(new ArrayList<>(sources));
        this.profile = profile == null ? OperatingProfile.BALANCED : profile;
        this.mtpPolicy = mtpPolicy == null ? MtpPolicy.AUTO : mtpPolicy;
        this.cacheDir = cacheDir == null ? "" : cacheDir;
        this.kvOverride = kvOverride == null ? "" : kvOverride;
        this.contextLenOverride = Math.max(0, contextLenOverride);
        this.allowRemoteStreaming = allowRemoteStreaming;
        this.discoverSiblings = discoverSiblings;
    }

    public JSONObject toPersistentJson() throws JSONException {
        JSONArray arr = new JSONArray();
        for (BundleSource s : sources) arr.put(s.toJson());
        return new JSONObject()
            .put("id", id)
            .put("display_name", displayName)
            .put("sources", arr)
            .put("profile", profile.wireName)
            .put("mtp_policy", mtpPolicy.wireName)
            .put("cache_dir", cacheDir)
            .put("kv_override", kvOverride)
            .put("context_len_override", contextLenOverride)
            .put("allow_remote_streaming", allowRemoteStreaming)
            .put("discover_siblings", discoverSiblings);
    }

    public static BundleSpec fromPersistentJson(JSONObject obj) {
        ArrayList<BundleSource> srcs = new ArrayList<>();
        JSONArray arr = obj.optJSONArray("sources");
        if (arr != null) {
            for (int i = 0; i < arr.length(); i++) {
                JSONObject item = arr.optJSONObject(i);
                if (item != null) srcs.add(BundleSource.fromJson(item));
            }
        }
        return new BundleSpec(
            obj.optString("id", ""),
            obj.optString("display_name", "Model Bundle"),
            srcs,
            OperatingProfile.fromWire(obj.optString("profile", "balanced")),
            MtpPolicy.fromWire(obj.optString("mtp_policy", "auto")),
            obj.optString("cache_dir", ""),
            obj.optString("kv_override", ""),
            obj.optInt("context_len_override", 0),
            obj.optBoolean("allow_remote_streaming", false),
            obj.optBoolean("discover_siblings", false)
        );
    }
}
