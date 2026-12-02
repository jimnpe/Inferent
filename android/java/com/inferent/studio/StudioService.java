package com.inferent.studio;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Binder;
import android.os.Build;
import android.os.IBinder;
import android.system.Os;
import android.util.Log;

import java.io.File;

/**
 * Local Android Service keeping the in-process Rust {@code StudioServer}, active Hugging Face
 * GGUF downloads, and streaming GGUF-to-1.58-bit SNN conversions alive across Googlebook OS
 * freeform window resizes and workspace switches.
 */
public final class StudioService extends Service {
    private static final String TAG = "InferentStudioService";
    private static final String CHANNEL_ID = "inferent_snn_engine";
    private static final String CHANNEL_TRANSFERS = "inferent_transfers";
    private static final String CHANNEL_ALERTS = "inferent_alerts";
    private static final int NOTIFICATION_ID = 7860;

    private final IBinder binder = new LocalBinder();
    private volatile int activePort = -1;
    private volatile String lastError = "";

    public final class LocalBinder extends Binder {
        public StudioService getService() {
            return StudioService.this;
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        ensureNotificationChannels();
        ensureServerStarted();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        ensureNotificationChannels();
        promoteToForegroundSafe();
        ensureServerStarted();
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        ensureNotificationChannels();
        ensureServerStarted();
        return binder;
    }

    @Override
    public void onDestroy() {
        InferentNative.nativeStopServer();
        activePort = -1;
        super.onDestroy();
    }

    public int getActivePort() {
        if (activePort <= 0) {
            ensureServerStarted();
        }
        return activePort;
    }

    public String getLastError() {
        return lastError;
    }

    private static int transferNotifId(String jobId) {
        int h = (jobId != null) ? jobId.hashCode() : 0;
        if (h == Integer.MIN_VALUE) {
            h = 0;
        }
        return 8000 + (Math.abs(h) % 10000);
    }

    private PendingIntent openStudioPendingIntent() {
        Intent openIntent = new Intent(this, MainActivity.class);
        openIntent.setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        return PendingIntent.getActivity(
                this,
                0,
                openIntent,
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT
        );
    }

    private void ensureNotificationChannels() {
        try {
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.O) {
                return;
            }
            NotificationChannel engineCh = new NotificationChannel(
                    CHANNEL_ID,
                    getString(R.string.service_channel_name),
                    NotificationManager.IMPORTANCE_LOW
            );
            engineCh.setShowBadge(false);
            nm.createNotificationChannel(engineCh);

            NotificationChannel transferCh = new NotificationChannel(
                    CHANNEL_TRANSFERS,
                    getString(R.string.transfer_channel_name),
                    NotificationManager.IMPORTANCE_LOW
            );
            transferCh.setShowBadge(false);
            nm.createNotificationChannel(transferCh);

            NotificationChannel alertsCh = new NotificationChannel(
                    CHANNEL_ALERTS,
                    getString(R.string.alerts_channel_name),
                    NotificationManager.IMPORTANCE_DEFAULT
            );
            alertsCh.setShowBadge(true);
            nm.createNotificationChannel(alertsCh);
        } catch (Throwable t) {
            Log.w(TAG, "Notification channel setup skipped: " + t.getMessage());
        }
    }

    public void showTransferProgress(String jobId, String title, String detail, int percent, boolean indeterminate) {
        try {
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm == null) {
                return;
            }
            ensureNotificationChannels();
            int clamped = Math.max(0, Math.min(100, percent));
            Notification.Builder builder = (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
                    ? new Notification.Builder(this, CHANNEL_TRANSFERS)
                    : new Notification.Builder(this);
            Notification notification = builder
                    .setContentTitle(title != null && !title.isEmpty() ? title : "Downloading model")
                    .setContentText(detail != null ? detail : "")
                    .setSmallIcon(android.R.drawable.stat_sys_download)
                    .setContentIntent(openStudioPendingIntent())
                    .setOnlyAlertOnce(true)
                    .setOngoing(true)
                    .setProgress(100, clamped, indeterminate)
                    .build();
            nm.notify(transferNotifId(jobId), notification);
        } catch (Throwable t) {
            Log.w(TAG, "Transfer progress notification skipped: " + t.getMessage());
        }
    }

    public void showAlertNotification(String jobId, String title, String detail, boolean isError) {
        try {
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm == null) {
                return;
            }
            ensureNotificationChannels();
            int id = transferNotifId(jobId);
            nm.cancel(id);
            Notification.Builder builder = (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
                    ? new Notification.Builder(this, CHANNEL_ALERTS)
                    : new Notification.Builder(this);
            Notification notification = builder
                    .setContentTitle(title != null && !title.isEmpty() ? title : "Inferent Studio")
                    .setContentText(detail != null ? detail : "")
                    .setSmallIcon(isError
                            ? android.R.drawable.stat_notify_error
                            : android.R.drawable.stat_sys_download_done)
                    .setContentIntent(openStudioPendingIntent())
                    .setAutoCancel(true)
                    .build();
            nm.notify(id + 20000, notification);
        } catch (Throwable t) {
            Log.w(TAG, "Alert notification skipped: " + t.getMessage());
        }
    }

    public void cancelTransferNotification(String jobId) {
        try {
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm != null) {
                nm.cancel(transferNotifId(jobId));
            }
        } catch (Throwable ignored) {
            // Best-effort cancellation.
        }
    }

    private synchronized void ensureServerStarted() {
        if (activePort > 0) {
            return;
        }
        try {
            // Mark native environment as Googlebook OS (Android desktop) for /api/system/info diagnostics.
            try {
                Os.setenv("INFERENT_GOOGLEBOOK_OS", "1", true);
            } catch (Throwable ignored) {
                // Non-fatal if restricted by platform policy.
            }

            File baseDir = getExternalFilesDir(null);
            if (baseDir == null) {
                baseDir = getFilesDir();
            }
            File modelsDir = new File(baseDir, "models");
            File dataDir = new File(baseDir, "data");
            if (!modelsDir.exists()) {
                modelsDir.mkdirs();
            }
            if (!dataDir.exists()) {
                dataDir.mkdirs();
            }

            int port = InferentNative.nativeStartServer(
                    modelsDir.getAbsolutePath(),
                    dataDir.getAbsolutePath()
            );
            if (port > 0) {
                activePort = port;
                lastError = "";
                Log.i(TAG, "Inferent Studio server listening on 127.0.0.1:" + port
                        + " (SIMD=" + InferentNative.nativeGetSimdBackend() + ")");
            } else {
                lastError = InferentNative.nativeGetLastError();
                Log.e(TAG, "Failed to start native StudioServer: " + lastError);
            }
        } catch (Throwable t) {
            lastError = t.getMessage() != null ? t.getMessage() : t.toString();
            Log.e(TAG, "Exception starting native StudioServer", t);
        }
    }

    private void promoteToForegroundSafe() {
        try {
            ensureNotificationChannels();
            Notification.Builder builder = (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
                    ? new Notification.Builder(this, CHANNEL_ID)
                    : new Notification.Builder(this);

            Notification notification = builder
                    .setContentTitle(getString(R.string.service_notification_title))
                    .setContentText(getString(R.string.service_notification_text))
                    .setSmallIcon(android.R.drawable.stat_notify_sync_noanim)
                    .setContentIntent(openStudioPendingIntent())
                    .setOngoing(true)
                    .build();

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
            } else {
                startForeground(NOTIFICATION_ID, notification);
            }
        } catch (Throwable t) {
            // Foreground promotion is best-effort; in-process server still runs smoothly while app is open.
            Log.w(TAG, "Foreground notification skipped: " + t.getMessage());
        }
    }
}
