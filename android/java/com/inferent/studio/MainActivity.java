package com.inferent.studio;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ComponentName;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.IBinder;
import android.provider.MediaStore;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;

/**
 * Native Googlebook OS (Android) desktop-window Activity hosting Inferent 1.58-Bit SNN Studio.
 *
 * Connects the full hardware-accelerated ChatGPT-style Studio UI directly to the in-process
 * pure-Rust {@code StudioServer} on {@code 127.0.0.1:<port>}, integrating Android's native file
 * picker (for importing local {@code .gguf} checkpoints) and scoped-storage Downloads exports.
 */
public final class MainActivity extends Activity {
    private static final int REQ_FILE_CHOOSER = 4101;
    private static final int REQ_NOTIFICATIONS = 4102;

    private FrameLayout rootLayout;
    private WebView webView;
    private TextView statusView;
    private ValueCallback<Uri[]> pendingFileCallback;

    private StudioService studioService;
    private boolean serviceBound = false;
    private boolean loadedUrl = false;

    private final ServiceConnection serviceConn = new ServiceConnection() {
        @Override
        public void onServiceConnected(ComponentName name, IBinder binder) {
            StudioService.LocalBinder local = (StudioService.LocalBinder) binder;
            studioService = local.getService();
            serviceBound = true;
            bootIntoLocalStudio();
        }

        @Override
        public void onServiceDisconnected(ComponentName name) {
            serviceBound = false;
            studioService = null;
        }
    };

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        requestNotificationsPermissionIfNeeded();

        rootLayout = new FrameLayout(this);
        rootLayout.setBackgroundColor(Color.parseColor("#111317"));

        webView = new WebView(this);
        webView.setBackgroundColor(Color.parseColor("#111317"));
        webView.setVisibility(View.INVISIBLE);

        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(true);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);
        settings.setBuiltInZoomControls(false);
        settings.setSupportMultipleWindows(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setCacheMode(WebSettings.LOAD_NO_CACHE);
        webView.clearCache(true);

        webView.addJavascriptInterface(new AndroidBridge(), "InferentAndroid");

        webView.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                String host = uri.getHost();
                if ("127.0.0.1".equals(host) || "localhost".equals(host)) {
                    return false;
                }
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, uri));
                } catch (Throwable ignored) {
                    // Ignore if no browser handler is installed.
                }
                return true;
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                super.onPageFinished(view, url);
                statusView.setVisibility(View.GONE);
                webView.setVisibility(View.VISIBLE);
            }
        });

        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(
                    WebView view,
                    ValueCallback<Uri[]> filePathCallback,
                    FileChooserParams fileChooserParams
            ) {
                if (pendingFileCallback != null) {
                    pendingFileCallback.onReceiveValue(null);
                }
                pendingFileCallback = filePathCallback;

                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("*/*");
                try {
                    startActivityForResult(
                            Intent.createChooser(intent, "Select a .gguf model file"),
                            REQ_FILE_CHOOSER
                    );
                    return true;
                } catch (Throwable t) {
                    pendingFileCallback = null;
                    return false;
                }
            }
        });

        statusView = new TextView(this);
        statusView.setText("Starting Inferent 1.58-Bit SNN Studio on Googlebook OS...");
        statusView.setTextColor(Color.parseColor("#ECEEF2"));
        statusView.setTextSize(15f);
        statusView.setGravity(Gravity.CENTER);
        statusView.setPadding(48, 48, 48, 48);

        rootLayout.addView(webView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
        ));
        rootLayout.addView(statusView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
        ));

        setContentView(rootLayout);

        Intent svcIntent = new Intent(this, StudioService.class);
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(svcIntent);
            } else {
                startService(svcIntent);
            }
        } catch (Throwable ignored) {
            try {
                startService(svcIntent);
            } catch (Throwable ignored2) {
                // Binding below will still create the service.
            }
        }
        bindService(svcIntent, serviceConn, Context.BIND_AUTO_CREATE);
    }

    private void requestNotificationsPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT >= 33) {
            try {
                final String perm = "android.permission.POST_NOTIFICATIONS";
                if (checkSelfPermission(perm) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
                    requestPermissions(new String[]{ perm }, REQ_NOTIFICATIONS);
                }
            } catch (Throwable ignored) {
                // Non-fatal if platform restricts runtime dialog.
            }
        }
    }

    private void bootIntoLocalStudio() {
        if (loadedUrl || studioService == null) {
            return;
        }
        new Thread(() -> {
            int port = studioService.getActivePort();
            if (port <= 0) {
                final String err = studioService.getLastError();
                runOnUiThread(() -> statusView.setText(
                        "Failed to start native Inferent SNN runtime:\n" + err
                ));
                return;
            }
            final String baseUrl = "http://127.0.0.1:" + port;
            waitForHealth(baseUrl + "/api/health");
            runOnUiThread(() -> {
                if (!loadedUrl) {
                    loadedUrl = true;
                    webView.loadUrl(baseUrl + "/");
                }
            });
        }, "inferent-ui-boot").start();
    }

    private static void waitForHealth(String healthUrl) {
        for (int attempt = 0; attempt < 40; attempt++) {
            HttpURLConnection conn = null;
            try {
                conn = (HttpURLConnection) new URL(healthUrl).openConnection();
                conn.setConnectTimeout(250);
                conn.setReadTimeout(250);
                if (conn.getResponseCode() == 200) {
                    return;
                }
            } catch (Throwable ignored) {
                // Wait briefly for listener accept loop.
            } finally {
                if (conn != null) {
                    conn.disconnect();
                }
            }
            try {
                Thread.sleep(50);
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                return;
            }
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_FILE_CHOOSER && pendingFileCallback != null) {
            Uri[] result = null;
            if (resultCode == Activity.RESULT_OK && data != null && data.getData() != null) {
                result = new Uri[]{ data.getData() };
            }
            pendingFileCallback.onReceiveValue(result);
            pendingFileCallback = null;
        }
    }

    @Override
    public boolean onKeyDown(int keyCode, KeyEvent event) {
        if (keyCode == KeyEvent.KEYCODE_BACK && webView != null && webView.canGoBack()) {
            webView.goBack();
            return true;
        }
        return super.onKeyDown(keyCode, event);
    }

    @Override
    protected void onDestroy() {
        if (serviceBound) {
            unbindService(serviceConn);
            serviceBound = false;
        }
        if (webView != null) {
            webView.destroy();
            webView = null;
        }
        super.onDestroy();
    }

    private final class AndroidBridge {
        @JavascriptInterface
        public void notifyProgress(String jobId, String title, String detail, int percent, boolean indeterminate) {
            StudioService svc = studioService;
            if (svc != null) {
                svc.showTransferProgress(jobId, title, detail, percent, indeterminate);
            }
        }

        @JavascriptInterface
        public void notifyComplete(String jobId, String title, String detail, boolean isError) {
            StudioService svc = studioService;
            if (svc != null) {
                svc.showAlertNotification(jobId, title, detail, isError);
            }
        }

        @JavascriptInterface
        public void dismissNotification(String jobId) {
            StudioService svc = studioService;
            if (svc != null) {
                svc.cancelTransferNotification(jobId);
            }
        }

        @JavascriptInterface
        public String saveExport(String filename, String content) {
            String safeName = filename.replaceAll("[^A-Za-z0-9._-]", "_");
            byte[] bytes = content.getBytes(StandardCharsets.UTF_8);

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                try {
                    ContentValues values = new ContentValues();
                    values.put(MediaStore.Downloads.DISPLAY_NAME, safeName);
                    values.put(
                            MediaStore.Downloads.MIME_TYPE,
                            safeName.endsWith(".json") ? "application/json" : "text/markdown"
                    );
                    values.put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/Inferent");
                    ContentResolver resolver = getContentResolver();
                    Uri uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
                    if (uri != null) {
                        try (OutputStream out = resolver.openOutputStream(uri)) {
                            if (out != null) {
                                out.write(bytes);
                                out.flush();
                                return "Downloads/Inferent/" + safeName;
                            }
                        }
                    }
                } catch (Throwable ignored) {
                    // Fall back to app-specific Downloads folder below.
                }
            }

            try {
                File dir = getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS);
                if (dir == null) {
                    dir = getFilesDir();
                }
                File outFile = new File(dir, safeName);
                try (FileOutputStream fos = new FileOutputStream(outFile)) {
                    fos.write(bytes);
                    fos.flush();
                }
                return outFile.getAbsolutePath();
            } catch (Throwable t) {
                return "error: " + t.getMessage();
            }
        }
    }
}
