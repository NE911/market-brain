package ai.marketbrain.app;

import android.Manifest;
import android.app.Activity;
import android.app.AlarmManager;
import android.app.AlertDialog;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.widget.Toast;
import android.text.InputType;
import android.view.KeyEvent;
import android.webkit.JavascriptInterface;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.EditText;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;

import java.io.File;
import java.util.Calendar;

/**
 * Market Brain for Android (same pattern as Personal AI OS).
 *  - "On this phone": starts Market Brain's Python web app inside the app (Chaquopy) and shows it. Everything
 *    runs on the phone: data download, 10-year tests, forecasts, reasons, track record.
 *  - "On my PC": shows the web app running on your PC (python -m brain web --lan), same Wi-Fi.
 *  - "Online copy": shows the free GitHub Pages copy (read-only daily results), works anywhere.
 * Long-press Back to switch. A morning reminder (08:40) opens the app; the app posts the bullish/bearish summary.
 */
public class MainActivity extends Activity {
    static final String CHANNEL = "mb_summary";
    private WebView web;
    private SharedPreferences prefs;
    private static boolean serverStarted = false;
    private boolean startFailed = false;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        prefs = getSharedPreferences("mb", MODE_PRIVATE);
        web = new WebView(this); setContentView(web);
        web.setBackgroundColor(0xFFF5F7FA);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true); s.setDomStorageEnabled(true);
        web.setWebViewClient(new WebViewClient() {
            @Override public void onReceivedError(WebView v, android.webkit.WebResourceRequest r, android.webkit.WebResourceError err) {
                if (r != null && r.isForMainFrame()) showOffline();      // no internet: a clear page with a Retry button
            }
        });
        web.addJavascriptInterface(new Bridge(), "MBPhone");
        makeChannel();
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 1);
        scheduleMorningReminder(this);
        open();
        handleInstallStatus(getIntent());
    }

    /** Native app updates (rare): if the update repository has a newer APK, offer to download it. */
    private void checkApkUpdate() {
        final String repo = getString(R.string.update_repo);
        if (repo.isEmpty()) return;
        new Thread(() -> {
            try {
                java.net.HttpURLConnection c = (java.net.HttpURLConnection) new java.net.URL(
                    "https://github.com/" + repo + "/releases/download/apk-latest/apk.json").openConnection();
                c.setConnectTimeout(8000); c.setReadTimeout(8000); c.setInstanceFollowRedirects(true);
                if (c.getResponseCode() != 200) return;
                java.io.InputStream in = c.getInputStream(); byte[] buf = new byte[8192]; java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream();
                for (int n; (n = in.read(buf)) > 0; ) o.write(buf, 0, n);
                final org.json.JSONObject j = new org.json.JSONObject(o.toString("UTF-8"));
                final long latest = j.optLong("version_code", 0);
                android.content.pm.PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), 0);
                long mine = Build.VERSION.SDK_INT >= 28 ? pi.getLongVersionCode() : pi.versionCode;
                final String url = j.optString("url", "");
                if (latest > mine && url.startsWith("https://github.com/" + repo + "/") && prefs.getLong("apk_skip", 0) != latest) {
                    runOnUiThread(() -> new AlertDialog.Builder(this).setTitle("Market Brain app update")
                        .setMessage("A newer version of the app is ready (" + j.optString("version_name", "") + "). Update now? "
                            + "It downloads inside the app; Android asks you to confirm the install. Your settings stay.")
                        .setPositiveButton("Update", (d, w) -> installUpdate(url))
                        .setNegativeButton("Later", null)
                        .setNeutralButton("Skip this version", (d, w) -> prefs.edit().putLong("apk_skip", latest).apply()).show());
                }
            } catch (Throwable ignored) { }
        }, "mb-apk-update").start();
    }

    /** In-app update: download the new APK from GitHub and hand it to Android's installer (no browser, no new download page). */
    private void installUpdate(final String url) {
        if (Build.VERSION.SDK_INT >= 26 && !getPackageManager().canRequestPackageInstalls()) {
            Toast.makeText(this, "Allow Market Brain to install updates, then tap Update again", Toast.LENGTH_LONG).show();
            startActivity(new Intent(android.provider.Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                android.net.Uri.parse("package:" + getPackageName())));
            return;
        }
        Toast.makeText(this, "Downloading the update...", Toast.LENGTH_SHORT).show();
        new Thread(() -> {
            try {
                java.net.HttpURLConnection c = (java.net.HttpURLConnection) new java.net.URL(url).openConnection();
                c.setInstanceFollowRedirects(true); c.setConnectTimeout(15000); c.setReadTimeout(60000);
                android.content.pm.PackageInstaller pkg = getPackageManager().getPackageInstaller();
                android.content.pm.PackageInstaller.SessionParams sp =
                    new android.content.pm.PackageInstaller.SessionParams(android.content.pm.PackageInstaller.SessionParams.MODE_FULL_INSTALL);
                int id = pkg.createSession(sp);
                try (android.content.pm.PackageInstaller.Session ses = pkg.openSession(id);
                     java.io.InputStream in = c.getInputStream(); java.io.OutputStream out = ses.openWrite("market-brain", 0, -1)) {
                    byte[] buf = new byte[65536];
                    for (int n; (n = in.read(buf)) > 0; ) out.write(buf, 0, n);
                    ses.fsync(out);
                    out.close();
                    Intent done = new Intent(this, MainActivity.class).setAction("MB_INSTALL_STATUS");
                    int fl = android.app.PendingIntent.FLAG_UPDATE_CURRENT | (Build.VERSION.SDK_INT >= 31 ? android.app.PendingIntent.FLAG_MUTABLE : 0);
                    ses.commit(android.app.PendingIntent.getActivity(this, 7, done, fl).getIntentSender());
                }
            } catch (Throwable t) {
                runOnUiThread(() -> Toast.makeText(this, "Update failed: " + t.getMessage(), Toast.LENGTH_LONG).show());
            }
        }, "mb-apk-install").start();
    }

    private void handleInstallStatus(Intent i) {
        if (i == null || !"MB_INSTALL_STATUS".equals(i.getAction())) return;
        int st = i.getIntExtra(android.content.pm.PackageInstaller.EXTRA_STATUS, -999);
        if (st == android.content.pm.PackageInstaller.STATUS_PENDING_USER_ACTION) {
            Intent confirm = i.getParcelableExtra(Intent.EXTRA_INTENT);
            if (confirm != null) startActivity(confirm);
        } else if (st != android.content.pm.PackageInstaller.STATUS_SUCCESS && st != -999) {
            Toast.makeText(this, "Update not installed: " + i.getStringExtra(android.content.pm.PackageInstaller.EXTRA_STATUS_MESSAGE), Toast.LENGTH_LONG).show();
        }
    }

    @Override protected void onResume() {            // look for app updates at most every 6 hours while in use
        super.onResume();
        long now = System.currentTimeMillis();
        if (now - prefs.getLong("apk_checked", 0) > 6 * 3600_000L) { prefs.edit().putLong("apk_checked", now).apply(); checkApkUpdate(); }
    }

    @Override protected void onNewIntent(Intent i) { super.onNewIntent(i); handleInstallStatus(i); }

    /** JavaScript bridge: the web app calls MBPhone.notify(title, text) after the daily forecast. */
    class Bridge {
        @JavascriptInterface public void notify(String title, String text) { postSummary(MainActivity.this, title, text, 1); }
        @JavascriptInterface public String mode() { return prefs.getString("mode", ""); }
        @JavascriptInterface public void retry() { runOnUiThread(() -> web.loadUrl(onlineDefault())); }
    }

    private void makeChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel ch = new NotificationChannel(CHANNEL, "Daily market summary", NotificationManager.IMPORTANCE_DEFAULT);
            ch.setDescription("Bullish / bearish summary after each daily forecast");
            ((NotificationManager) getSystemService(NOTIFICATION_SERVICE)).createNotificationChannel(ch);
        }
    }

    static void postSummary(Context c, String title, String text, int id) {
        Intent open = new Intent(c, MainActivity.class).setFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        PendingIntent pi = PendingIntent.getActivity(c, id, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        android.app.Notification.Builder nb = Build.VERSION.SDK_INT >= 26
                ? new android.app.Notification.Builder(c, CHANNEL) : new android.app.Notification.Builder(c);
        nb.setSmallIcon(android.R.drawable.ic_menu_info_details).setContentTitle(title).setContentText(text.split("\n").length > 1 ? text.split("\n")[1] : text)
          .setStyle(new android.app.Notification.BigTextStyle().bigText(text)).setAutoCancel(true).setContentIntent(pi);
        ((NotificationManager) c.getSystemService(NOTIFICATION_SERVICE)).notify(id, nb.build());
    }

    /** Daily 08:40 reminder (Mon-Fri is checked when it fires). Free, on-device, no internet needed. */
    static void scheduleMorningReminder(Context c) {
        AlarmManager am = (AlarmManager) c.getSystemService(ALARM_SERVICE);
        Intent i = new Intent(c, MorningReminder.class);
        PendingIntent pi = PendingIntent.getBroadcast(c, 7, i, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Calendar cal = Calendar.getInstance();
        cal.set(Calendar.HOUR_OF_DAY, 8); cal.set(Calendar.MINUTE, 40); cal.set(Calendar.SECOND, 0);
        if (cal.getTimeInMillis() < System.currentTimeMillis()) cal.add(Calendar.DAY_OF_YEAR, 1);
        am.setInexactRepeating(AlarmManager.RTC_WAKEUP, cal.getTimeInMillis(), AlarmManager.INTERVAL_DAY, pi);
    }

    /** The free online copy built by GitHub: https://<owner>.github.io/<repo>/ from the update source. */
    private String onlineDefault() {
        String repo = getString(R.string.update_repo).trim();
        if (repo.startsWith("https://")) return repo.endsWith("/") ? repo : repo + "/";
        String[] p = repo.split("/");
        return p.length == 2 ? "https://" + p[0].toLowerCase() + ".github.io/" + p[1] + "/" : "https://github.com/";
    }

    private void showOffline() {
        web.loadDataWithBaseURL(null, "<html><body style='margin:0;padding:28px;font-family:sans-serif;background:#f5f7fa'>"
            + "<div style='font-size:20px;font-weight:700'>Market Brain needs the internet</div>"
            + "<div style='margin:12px 0 20px;color:#444'>Check Wi-Fi or mobile data, then tap Retry.</div>"
            + "<button onclick='MBPhone.retry()' style='font-size:16px;padding:12px 22px;border:0;border-radius:10px;background:#2c4fd6;color:#fff'>Retry</button>"
            + "</body></html>", "text/html", "utf-8", null);
    }

    /** Always the online copy (GitHub Pages): same data as the laptop, nothing to choose. */
    private void open() {
        prefs.edit().putString("mode", "online").putString("url", onlineDefault()).putString("online_url", onlineDefault()).apply();
        web.getSettings().setCacheMode(android.webkit.WebSettings.LOAD_DEFAULT);
        web.loadUrl(onlineDefault());
    }

    private void choose() {
        new AlertDialog.Builder(this).setTitle("Where should Market Brain run?").setCancelable(false)
            .setItems(new String[]{"On this phone - full app, synced with the laptop (recommended)", "Online copy - view only", "On my PC (same Wi-Fi)"}, (d, which) -> {
                if (which == 0) { prefs.edit().putString("mode", "phone").apply(); startOnPhone(); }
                else if (which == 1) { prefs.edit().putString("mode", "online").putString("url", onlineDefault()).putString("online_url", onlineDefault()).apply(); web.loadUrl(onlineDefault()); }
                else askUrl("pc");
            }).show();
    }

    private void askUrl(final String mode) {
        final EditText e = new EditText(this); e.setInputType(InputType.TYPE_TEXT_VARIATION_URI);
        e.setText(prefs.getString(mode + "_url", mode.equals("pc") ? "http://192.168.1.10:8790/" : onlineDefault()));
        new AlertDialog.Builder(this).setTitle(mode.equals("pc") ? "PC address (shown when you start Market Brain on the PC)" : "Online copy address")
            .setView(e).setCancelable(false)
            .setPositiveButton("Open", (d, w) -> { String u = e.getText().toString().trim();
                prefs.edit().putString("mode", mode).putString("url", u).putString(mode + "_url", u).apply(); web.loadUrl(u); })
            .setNegativeButton("Back", (d, w) -> choose()).show();
    }

    private void startOnPhone() {
        if (!serverStarted) {
            serverStarted = true;
            final File data = new File(getFilesDir(), "mb-data"); data.mkdirs();
            final Python py = Python.getInstance();
            PyObject env = py.getModule("os").get("environ");
            env.callAttr("__setitem__", "MB_DATA_DIR", data.getAbsolutePath());
            env.callAttr("__setitem__", "MB_HOST", "127.0.0.1");
            env.callAttr("__setitem__", "MB_PORT", "8790");
            env.callAttr("__setitem__", "MB_ANDROID", "1");
            env.callAttr("__setitem__", "MB_SINGLE_PROCESS", "1");
            new Thread(() -> {
                try { py.getModule("mb_boot").callAttr("main", getFilesDir().getAbsolutePath(), getString(R.string.update_repo)); }
                catch (Throwable t) {
                    serverStarted = false;
                    final String msg = android.text.TextUtils.htmlEncode(String.valueOf(t));
                    runOnUiThread(() -> showStartError(msg));
                }
            }, "mb-server").start();
        }
        web.loadDataWithBaseURL(null, "<html><body style='margin:0;height:100vh;display:grid;place-items:center;background:#0f2a4a;"
            + "color:#fff;font-family:sans-serif'><div style='text-align:center'><div style='font-size:22px;font-weight:700'>📈 Market Brain</div>"
            + "<div style='opacity:.75;margin-top:8px;font-size:14px'>Starting on this phone…</div></div></body></html>", "text/html", "utf-8", null);
        web.postDelayed(() -> { if (!startFailed) web.loadUrl("http://127.0.0.1:8790/"); }, 2500);
    }

    private void showStartError(String msg) {
        startFailed = true;
        web.loadDataWithBaseURL(null, "<html><body style='margin:0;padding:24px;font-family:sans-serif'>"
            + "<div style='font-size:20px;font-weight:700'>Market Brain could not start on this phone</div>"
            + "<div style='margin:12px 0'>Long-press Back to use \"On my PC\" or the online copy instead.</div>"
            + "<pre style='white-space:pre-wrap;font-size:12px;opacity:.7'>" + msg + "</pre></body></html>", "text/html", "utf-8", null);
    }

    @Override public boolean onKeyLongPress(int k, KeyEvent e) {
        if (k == KeyEvent.KEYCODE_BACK) { web.reload(); return true; }   // long-press Back = refresh
        return super.onKeyLongPress(k, e);
    }
    @Override public boolean onKeyDown(int k, KeyEvent e) {
        if (k == KeyEvent.KEYCODE_BACK) { e.startTracking(); return true; }
        return super.onKeyDown(k, e);
    }
    @Override public boolean onKeyUp(int k, KeyEvent e) {
        if (k == KeyEvent.KEYCODE_BACK && !e.isCanceled()) { if (web.canGoBack()) web.goBack(); else moveTaskToBack(true); return true; }
        return super.onKeyUp(k, e);
    }

    @Override
    public void onBackPressed() {
        if (web != null && web.canGoBack()) { web.goBack(); return; }
        finish();
    }
}
