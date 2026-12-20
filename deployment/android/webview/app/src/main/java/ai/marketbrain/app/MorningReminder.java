package ai.marketbrain.app;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

import java.util.Calendar;

/** Fires around 08:40 every day; on weekdays it posts "Tap for today's forecast". Opening the app runs the forecast. */
public class MorningReminder extends BroadcastReceiver {
    @Override public void onReceive(Context c, Intent i) {
        int d = Calendar.getInstance().get(Calendar.DAY_OF_WEEK);
        if (d == Calendar.SATURDAY || d == Calendar.SUNDAY) return;
        MainActivity.postSummary(c, "Market Brain", "Good morning! Tap to see today's bullish / bearish forecast.", 2);
    }
}
