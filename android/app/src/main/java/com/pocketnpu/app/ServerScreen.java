package com.pocketnpu.app;

import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;

import com.pocketnpu.app.ui.DesignTokens;
import com.pocketnpu.app.ui.QrCodeView;
import com.pocketnpu.app.ui.UiKit;
import com.pocketnpu.engine.LocalOpenAiServer;

import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/** OpenAI-compatible Local & Authenticated LAN Server management destination. */
final class ServerScreen {
    private final MainActivity activity;
    private DesignTokens t;

    private TextView statusBadge, endpointText, statsText, logsText, codePreview;
    private QrCodeView qrView;
    private Button startStopBtn;
    private EditText portInput, keyInput, rateInput;
    private Switch lanSwitch;
    private boolean revealKey = false;
    private boolean monitoringActive = false;
    private String selectedSnippetLang = "cURL";

    private final Runnable pollTask = new Runnable() {
        @Override
        public void run() {
            if (!monitoringActive) return;
            refresh();
            if (statusBadge != null) statusBadge.postDelayed(this, 1000L);
        }
    };

    ServerScreen(MainActivity activity, DesignTokens t) {
        this.activity = activity;
        this.t = t;
    }

    View buildView(DesignTokens tokens) {
        if (statusBadge != null) statusBadge.removeCallbacks(pollTask);
        revealKey = false;
        this.t = tokens;
        ScrollView sv = new ScrollView(activity);
        sv.setBackgroundColor(t.bgPrimary);
        LinearLayout page = new LinearLayout(activity);
        page.setOrientation(LinearLayout.VERTICAL);
        int p = DesignTokens.dp(activity, 14);
        page.setPadding(p, p, p, DesignTokens.dp(activity, 24));
        sv.addView(page);

        LinearLayout hdr = new LinearLayout(activity);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = UiKit.pageTitle(activity, t, "API server");
        hdr.addView(title, new LinearLayout.LayoutParams(0, -2, 1f));
        statusBadge = UiKit.badge(activity, "STOPPED", t.textSecondary, t.surfaceAlt, t.border);
        hdr.addView(statusBadge);
        page.addView(hdr);

        TextView sub = UiKit.label(activity, "Use the loaded model with OpenAI-compatible clients.", 12, t.textSecondary, false);
        sub.setPadding(0, DesignTokens.dp(activity, 2), 0, DesignTokens.dp(activity, 10));
        page.addView(sub);

        // Status & Metrics Card
        LinearLayout statCard = UiKit.card(activity, t);
        endpointText = UiKit.monoLabel(activity, "http://127.0.0.1:8080/v1", 13, t.accentSecondary);
        endpointText.setTextIsSelectable(true);
        statCard.addView(endpointText);
        statsText = UiKit.monoLabel(activity, "Active clients: 0 | Requests: 0 | Avg: 0 ms", 12, t.textSecondary);
        statsText.setPadding(0, DesignTokens.dp(activity, 6), 0, DesignTokens.dp(activity, 8));
        statCard.addView(statsText);

        LinearLayout btnRow = new LinearLayout(activity);
        startStopBtn = UiKit.primaryButton(activity, t, "Start Server");
        startStopBtn.setOnClickListener(v -> toggleServer());
        LinearLayout.LayoutParams s1 = new LinearLayout.LayoutParams(0, -2, 1f);
        s1.setMarginEnd(DesignTokens.dp(activity, 8));
        btnRow.addView(startStopBtn, s1);

        Button copyUrlBtn = UiKit.secondaryButton(activity, t, "Copy Endpoint");
        copyUrlBtn.setOnClickListener(v -> {
            String url = currentEndpointUrl();
            if (url.isEmpty()) activity.showFeedback("Enter a valid port first.", true);
            else UiKit.copyToClipboard(activity, "API endpoint", url);
        });
        btnRow.addView(copyUrlBtn);
        statCard.addView(btnRow);
        page.addView(statCard);

        // Configuration & Security Card
        LinearLayout cfgCard = UiKit.card(activity, t);
        cfgCard.addView(UiKit.label(activity, "Network and access", 15, t.textPrimary, true));

        String savedKey = activity.preferences().getString("server_api_key", "");
        if (savedKey.isEmpty()) {
            savedKey = LocalOpenAiServer.generateApiKey();
            activity.preferences().edit().putString("server_api_key", savedKey).apply();
        }
        lanSwitch = new Switch(activity);
        UiKit.styleSwitch(lanSwitch, t);
        lanSwitch.setText("Allow LAN access with a key");
        lanSwitch.setTextColor(t.textPrimary);
        lanSwitch.setMinHeight(DesignTokens.dp(activity, 48));
        lanSwitch.setChecked(activity.preferences().getBoolean("server_lan", false));
        cfgCard.addView(lanSwitch);

        LinearLayout portRow = new LinearLayout(activity);
        portInput = field("Port (1024-65535)", String.valueOf(activity.preferences().getInt("server_port", 8080)), true);
        rateInput = field("Rate Limit / min", String.valueOf(activity.preferences().getInt("server_rate_limit", 60)), true);
        LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(0, -2, 1f);
        plp.setMarginEnd(DesignTokens.dp(activity, 8));
        LinearLayout captions = new LinearLayout(activity);
        TextView portLabel = UiKit.label(activity, "Port", 12, t.textSecondary, true);
        TextView rateLabel = UiKit.label(activity, "Requests per minute", 12, t.textSecondary, true);
        portInput.setId(View.generateViewId());
        rateInput.setId(View.generateViewId());
        portLabel.setLabelFor(portInput.getId());
        rateLabel.setLabelFor(rateInput.getId());
        captions.addView(portLabel, new LinearLayout.LayoutParams(plp));
        captions.addView(rateLabel, new LinearLayout.LayoutParams(0, -2, 1f));
        captions.setPadding(0, 0, 0, DesignTokens.dp(activity, 6));
        cfgCard.addView(captions);
        portRow.addView(portInput, plp);
        portRow.addView(rateInput, new LinearLayout.LayoutParams(0, -2, 1f));
        cfgCard.addView(portRow);

        TextView keyLbl = UiKit.label(activity, "API key", 12, t.textSecondary, false);
        keyLbl.setPadding(0, DesignTokens.dp(activity, 10), 0, DesignTokens.dp(activity, 4));
        cfgCard.addView(keyLbl);

        keyInput = field("API Key", savedKey, false);
        keyInput.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        cfgCard.addView(keyInput);

        LinearLayout keyActs = new LinearLayout(activity);
        keyActs.setPadding(0, DesignTokens.dp(activity, 8), 0, 0);
        Button revBtn = UiKit.secondaryButton(activity, t, "Reveal");
        revBtn.setOnClickListener(v -> {
            revealKey = !revealKey;
            keyInput.setInputType(revealKey
                ? (InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD)
                : (InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD));
            revBtn.setText(revealKey ? "Hide" : "Reveal");
        });
        Button copyKeyBtn = UiKit.secondaryButton(activity, t, "Copy Key");
        copyKeyBtn.setOnClickListener(v -> UiKit.copyToClipboard(activity, "Bearer API Key", keyInput.getText().toString()));
        Button regenBtn = UiKit.secondaryButton(activity, t, "Rotate");
        regenBtn.setOnClickListener(v -> new android.app.AlertDialog.Builder(activity)
            .setTitle("Replace API key?")
            .setMessage("Connected clients will need the new key.")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Replace key", (dialog, which) -> {
            String next = LocalOpenAiServer.generateApiKey();
            keyInput.setText(next);
            activity.preferences().edit().putString("server_api_key", next).apply();
            try {
                activity.engine().server().updateAuthToken(next);
                activity.showFeedback("API key rotated.", false);
            } catch (Exception e) {
                activity.showFeedback(e.getMessage(), true);
            }
            updateCodePreview();
        }).show());
        LinearLayout.LayoutParams k1 = new LinearLayout.LayoutParams(0, -2, 1f);
        k1.setMarginEnd(DesignTokens.dp(activity, 6));
        LinearLayout.LayoutParams k2 = new LinearLayout.LayoutParams(0, -2, 1f);
        k2.setMarginEnd(DesignTokens.dp(activity, 6));
        keyActs.addView(revBtn, k1);
        keyActs.addView(copyKeyBtn, k2);
        keyActs.addView(regenBtn, new LinearLayout.LayoutParams(0, -2, 1f));
        cfgCard.addView(keyActs);
        page.addView(cfgCard);

        // QR Code Card (endpoint URL only; never puts raw secret key in visual QR)
        LinearLayout qrCard = UiKit.card(activity, t);
        qrCard.setGravity(Gravity.CENTER_HORIZONTAL);
        qrCard.addView(UiKit.label(activity, "Endpoint QR code", 15, t.textPrimary, true));
        TextView qrNote = UiKit.label(activity, "Only the address is shared. The key stays private.", 12, t.textSecondary, false);
        qrNote.setPadding(0, DesignTokens.dp(activity, 2), 0, DesignTokens.dp(activity, 8));
        qrCard.addView(qrNote);
        qrView = new QrCodeView(activity);
        int qSize = DesignTokens.dp(activity, 152);
        qrCard.addView(qrView, qSize, qSize);
        page.addView(qrCard);

        // API Code Examples Card
        LinearLayout codeCard = UiKit.card(activity, t);
        LinearLayout tabsRow = new LinearLayout(activity);
        tabsRow.setGravity(Gravity.CENTER_VERTICAL);
        tabsRow.addView(UiKit.label(activity, "API Client Examples", 15, t.textPrimary, true), new LinearLayout.LayoutParams(0, -2, 1f));
        for (String lang : new String[] {"cURL", "Python", "JS"}) {
            Button b = UiKit.secondaryButton(activity, t, lang);
            b.setMinimumWidth(0);
            b.setPadding(DesignTokens.dp(activity, 10), 0, DesignTokens.dp(activity, 10), 0);
            b.setOnClickListener(v -> {
                selectedSnippetLang = lang;
                updateCodePreview();
            });
            LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(-2, -2);
            blp.setMarginStart(DesignTokens.dp(activity, 4));
            tabsRow.addView(b, blp);
        }
        codeCard.addView(tabsRow);
        codePreview = UiKit.monoLabel(activity, "", 11, t.textPrimary);
        codePreview.setTextIsSelectable(true);
        codePreview.setPadding(DesignTokens.dp(activity, 10), DesignTokens.dp(activity, 10), DesignTokens.dp(activity, 10), DesignTokens.dp(activity, 10));
        codePreview.setBackground(UiKit.shape(activity, t.bgSecondary, 10, t.border, 1));
        LinearLayout.LayoutParams cpLp = new LinearLayout.LayoutParams(-1, -2);
        cpLp.topMargin = DesignTokens.dp(activity, 8);
        codeCard.addView(codePreview, cpLp);
        Button copyCodeBtn = UiKit.secondaryButton(activity, t, "Copy Code Example");
        LinearLayout.LayoutParams ccLp = new LinearLayout.LayoutParams(-1, -2);
        ccLp.topMargin = DesignTokens.dp(activity, 8);
        copyCodeBtn.setOnClickListener(v -> UiKit.copyToClipboard(activity, selectedSnippetLang + " example", codePreview.getText().toString()));
        codeCard.addView(copyCodeBtn, ccLp);
        page.addView(codeCard);

        // Request Log Card
        LinearLayout logCard = UiKit.card(activity, t);
        logCard.addView(UiKit.label(activity, "Recent HTTP Requests", 15, t.textPrimary, true));
        logsText = UiKit.monoLabel(activity, "No requests served yet.", 11, t.textSecondary);
        logsText.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        logCard.addView(logsText);
        page.addView(logCard);

        refresh();
        if (monitoringActive) setVisibleMonitoring(true);
        return sv;
    }

    void setVisibleMonitoring(boolean visible) {
        this.monitoringActive = visible;
        if (statusBadge != null) {
            statusBadge.removeCallbacks(pollTask);
            if (visible) {
                refresh();
                statusBadge.postDelayed(pollTask, 1000L);
            }
        }
    }

    private EditText field(String hint, String value, boolean numeric) {
        EditText et = new EditText(activity);
        et.setHint(hint);
        et.setText(value);
        et.setTextColor(t.textPrimary);
        et.setHintTextColor(t.textSecondary);
        et.setTextSize(14);
        int minH = DesignTokens.dp(activity, 48);
        et.setMinHeight(minH);
        et.setMinimumHeight(minH);
        et.setGravity(Gravity.CENTER_VERTICAL);
        et.setSingleLine(true);
        et.setInputType(numeric ? InputType.TYPE_CLASS_NUMBER : InputType.TYPE_CLASS_TEXT);
        int pH = DesignTokens.dp(activity, 12);
        int pV = DesignTokens.dp(activity, 10);
        et.setPadding(pH, pV, pH, pV);
        et.setBackground(UiKit.shape(activity, t.bgSecondary, 10, t.border, 1));
        return et;
    }

    private void toggleServer() {
        LocalOpenAiServer srv = activity.engine().server();
        if (srv.snapshot().running) {
            srv.stop();
            refresh();
            return;
        }
        int port;
        int rate;
        try {
            port = Integer.parseInt(portInput.getText().toString().trim());
        } catch (NumberFormatException ignored) {
            activity.showFeedback("Enter a port number between 1024 and 65535.", true);
            return;
        }
        if (port < 1024 || port > 65535) {
            activity.showFeedback("Port must be between 1024 and 65535.", true);
            return;
        }
        try {
            rate = Integer.parseInt(rateInput.getText().toString().trim());
        } catch (NumberFormatException ignored) {
            activity.showFeedback("Enter a valid rate limit (>= 1 req/min).", true);
            return;
        }
        if (rate < 1) {
            activity.showFeedback("Rate limit must be at least 1 req/min.", true);
            return;
        }
        boolean lan = lanSwitch.isChecked();
        String key = keyInput.getText().toString().trim();
        if (lan && key.isEmpty()) {
            activity.showFeedback("LAN access requires an API key.", true);
            return;
        }
        try {
            srv.start(lan, port, key, rate);
            activity.preferences().edit()
                .putBoolean("server_lan", lan)
                .putInt("server_port", port)
                .putInt("server_rate_limit", rate)
                .putString("server_api_key", key)
                .apply();
            activity.showFeedback("API server started.", false);
        } catch (Exception e) {
            activity.showFeedback(e.getMessage(), true);
        }
        refresh();
    }

    void refresh() {
        if (statusBadge == null) return;
        LocalOpenAiServer.StatusSnapshot s = activity.engine().server().snapshot();
        lanSwitch.setEnabled(!s.running);
        portInput.setEnabled(!s.running);
        rateInput.setEnabled(!s.running);
        keyInput.setEnabled(!s.running);
        statusBadge.setText(s.running ? "LISTENING" : "STOPPED");
        int c = s.running ? t.success : t.textSecondary;
        statusBadge.setTextColor(c);
        statusBadge.setBackground(UiKit.shape(activity, (c & 0x00FFFFFF) | 0x20000000, 99, c, 1));
        startStopBtn.setText(s.running ? "Stop Server" : "Start Server");
        String url = endpointFor(s);
        boolean auth = s.running ? s.authEnabled : !keyInput.getText().toString().trim().isEmpty();
        endpointText.setText((url.isEmpty() ? "Enter a valid port" : url) + "\nModel: " + s.activeModel + (auth ? " · Auth: Bearer" : ""));
        statsText.setText(String.format(Locale.US,
            "Active clients: %d | Total req: %d | Avg latency: %.0f ms | Last decode: %.1f t/s",
            s.activeClients, s.totalRequests, s.avgLatencyMs, s.lastDecodeTps));
        qrView.setVisibility(url.isEmpty() ? View.GONE : View.VISIBLE);
        if (!url.isEmpty()) qrView.setContent(url);
        updateCodePreview();

        if (s.logs.isEmpty()) {
            logsText.setText("No requests served yet.");
        } else {
            SimpleDateFormat sdf = new SimpleDateFormat("HH:mm:ss", Locale.US);
            StringBuilder lb = new StringBuilder();
            int n = Math.min(12, s.logs.size());
            for (int i = 0; i < n; i++) {
                LocalOpenAiServer.RequestLogEntry e = s.logs.get(i);
                lb.append(sdf.format(new Date(e.timestampMs))).append(' ')
                  .append(e.method).append(' ').append(e.path)
                  .append(" -> ").append(e.status).append(" (").append(e.latencyMs).append("ms)\n");
            }
            logsText.setText(lb.toString().trim());
        }
    }

    private String currentEndpointUrl() {
        return endpointFor(activity.engine().server().snapshot());
    }

    private String endpointFor(LocalOpenAiServer.StatusSnapshot s) {
        boolean lan = s.running ? "0.0.0.0".equals(s.host) : lanSwitch.isChecked();
        int port = s.port;
        if (!s.running) {
            try { port = Integer.parseInt(portInput.getText().toString()); }
            catch (NumberFormatException ignored) { return ""; }
            if (port < 1024 || port > 65535) return "";
        }
        String host = lan ? s.lanIp : "127.0.0.1";
        return "http://" + host + ":" + port + "/v1";
    }

    private void updateCodePreview() {
        if (codePreview == null) return;
        String url = currentEndpointUrl();
        if (url.isEmpty()) {
            codePreview.setText("Enter a valid port to preview the client example.");
            return;
        }
        String quoted = org.json.JSONObject.quote(activity.engine().activeModelLabel());
        String model = quoted.substring(1, quoted.length() - 1).replace("'", "\\u0027");
        String keyPlaceholder = "$POCKETNPU_API_KEY";
        if ("Python".equals(selectedSnippetLang)) {
            codePreview.setText("from openai import OpenAI\nclient = OpenAI(base_url=\"" + url + "\", api_key=\"<YOUR_KEY>\")\nresp = client.chat.completions.create(\n    model=\"" + model + "\",\n    messages=[{\"role\": \"user\", \"content\": \"Hello!\"}]\n)\nprint(resp.choices[0].message.content)");
        } else if ("JS".equals(selectedSnippetLang)) {
            codePreview.setText("const res = await fetch(\"" + url + "/chat/completions\", {\n  method: \"POST\",\n  headers: {\"Content-Type\": \"application/json\", \"Authorization\": \"Bearer <YOUR_KEY>\"},\n  body: JSON.stringify({model: \"" + model + "\", messages: [{role: \"user\", content: \"Hello!\"}]})\n});\nconsole.log(await res.json());");
        } else {
            codePreview.setText("curl -X POST " + url + "/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -H \"Authorization: Bearer " + keyPlaceholder + "\" \\\n  -d '{\"model\":\"" + model + "\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'");
        }
    }
}
