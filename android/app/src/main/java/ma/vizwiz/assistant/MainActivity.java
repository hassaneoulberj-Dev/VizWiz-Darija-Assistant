package ma.vizwiz.assistant;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.speech.tts.TextToSpeech;
import android.speech.tts.Voice;
import android.text.InputType;
import android.view.View;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.RadioGroup;
import android.widget.RadioButton;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.net.SocketTimeoutException;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final int CAMERA = 10, GALLERY = 11, LIMIT = 20 * 1024 * 1024;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private SharedPreferences prefs;
    private TextToSpeech tts;
    private boolean voiceReady, busy, active;
    private String caption = "";
    private android.media.MediaPlayer player;
    private File englishAudio, darijaAudio;
    private String audioProblem = "";
    private String darijaCaption = "", translationProblem = "";
    private boolean darijaSelected = true, ttsReady = false;
    private TextView originalCaption, translationStatus;
    private Voice englishVoice, arabicVoice;
    private File selectedPhoto;
    private ImageView preview;
    private TextView status, result, details, voiceStatus;
    private ProgressBar progress;
    private Button camera, gallery, analyse, repeat, connection;
    private CheckBox automaticVoice;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        prefs = getSharedPreferences("connection", MODE_PRIVATE);
        buildScreen();
        if (saved != null) {
            caption = saved.getString("caption", "");
            darijaCaption = saved.getString("darija", "");
            translationProblem = saved.getString("translationProblem", "");
        }
        File previous = new File(getCacheDir(), "selected.image");
        if (previous.isFile()) {
            selectedPhoto = previous;
            showPreview(previous);
        }
        renderCaption();
        updateButtons();
        refreshVoices();
    }

    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }
    private GradientDrawable surface(int color) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color); d.setCornerRadius(dp(18)); return d;
    }
    private TextView text(LinearLayout parent, String value, int size, boolean bold) {
        TextView view = new TextView(this);
        view.setText(value); view.setTextSize(size); view.setTextColor(Color.rgb(23, 48, 59));
        view.setPadding(0, dp(8), 0, dp(8));
        if (bold) view.setTypeface(null, Typeface.BOLD);
        parent.addView(view); return view;
    }
    private Button button(LinearLayout parent, String label, boolean primary, View.OnClickListener action) {
        Button b = new Button(this); b.setText(label); b.setAllCaps(false); b.setTextSize(17);
        b.setTextColor(primary ? Color.WHITE : Color.rgb(8, 107, 99));
        b.setBackground(surface(primary ? Color.rgb(8, 127, 117) : Color.rgb(223, 238, 235)));
        b.setPadding(dp(12), dp(10), dp(12), dp(10)); b.setMinHeight(dp(54));
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-1, -2);
        p.setMargins(0, dp(6), 0, dp(6)); parent.addView(b, p); b.setOnClickListener(action); return b;
    }
    private void buildScreen() {
        ScrollView scroll = new ScrollView(this); scroll.setFillViewport(true);
        scroll.setBackgroundColor(Color.rgb(243, 247, 248));
        LinearLayout column = new LinearLayout(this); column.setOrientation(LinearLayout.VERTICAL);
        column.setPadding(dp(22), dp(20), dp(22), dp(28)); scroll.addView(column);
        text(column, "VIZWIZ  /  VISION", 13, true);
        text(column, "Une photo, une description.", 27, true);
        text(column, "Photographiez une scène et écoutez ce que votre modèle décrit.", 16, false);
        connection = button(column, "Connexion au PC", false, v -> showConnection());
        status = text(column, "Connectez le téléphone et le PC au même Wi-Fi.", 15, false);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        preview = new ImageView(this); preview.setScaleType(ImageView.ScaleType.FIT_CENTER);
        preview.setBackground(surface(Color.WHITE)); preview.setContentDescription("Aperçu de la photo sélectionnée");
        column.addView(preview, new LinearLayout.LayoutParams(-1, dp(220)));
        camera = button(column, "Prendre une photo", true, v -> capture());
        gallery = button(column, "Choisir une image", false, v -> choose());
        analyse = button(column, "Décrire la photo", true, v -> describe());
        progress = new ProgressBar(this); progress.setVisibility(View.GONE);
        column.addView(progress, new LinearLayout.LayoutParams(-1, dp(38)));
        text(column, "LANGUE DE LA DESCRIPTION", 13, true);
        RadioGroup languages = new RadioGroup(this);
        languages.setOrientation(LinearLayout.HORIZONTAL);
        RadioButton darija = new RadioButton(this); darija.setId(101); darija.setText("Darija / الدارجة");
        RadioButton english = new RadioButton(this); english.setId(102); english.setText("English");
        languages.addView(darija); languages.addView(english); column.addView(languages);
        darijaSelected = prefs.getBoolean("darijaSelected", true);
        languages.check(darijaSelected ? 101 : 102);
        languages.setOnCheckedChangeListener((group, checked) -> {
            stopAudio(); darijaSelected = checked == 101;
            prefs.edit().putBoolean("darijaSelected", darijaSelected).apply();
            if (tts != null) tts.stop();
            renderCaption(); refreshVoices(); updateButtons();
        });
        text(column, "DESCRIPTION", 13, true);
        result = text(column, "La description apparaîtra ici.", 21, false);
        result.setTextIsSelectable(true); result.setPadding(dp(16), dp(16), dp(16), dp(16));
        result.setBackground(surface(Color.WHITE));
        originalCaption = text(column, "", 15, false);
        originalCaption.setTextIsSelectable(true);
        translationStatus = text(column, "Traduction et audio Gemini via le PC. Internet requis sur le PC.", 13, false);
        details = text(column, "Votre modèle BLIP fonctionne sur le PC.", 13, false);
        automaticVoice = new CheckBox(this); automaticVoice.setText("Lire automatiquement la description");
        automaticVoice.setTextSize(15); automaticVoice.setChecked(prefs.getBoolean("autoVoice", true));
        automaticVoice.setOnCheckedChangeListener((v, checked) -> prefs.edit().putBoolean("autoVoice", checked).apply());
        column.addView(automaticVoice);
        repeat = button(column, "Réécouter", false, v -> speak());
        button(column, "Arrêter la voix", false, v -> { if (tts != null) tts.stop(); });
        voiceStatus = text(column, "Les audios seront reçus du PC.", 13, false);

        text(column, "Les descriptions peuvent contenir des erreurs. Le modèle décrit l’image ; il ne vérifie pas la sécurité d’une situation.", 12, false);
        setContentView(scroll);
    }

    private void updateButtons() {
        camera.setEnabled(!busy); gallery.setEnabled(!busy); connection.setEnabled(!busy);
        analyse.setEnabled(!busy && selectedPhoto != null);
        repeat.setEnabled(voiceReady && !(darijaSelected ? darijaCaption : caption).isEmpty());
        progress.setVisibility(busy ? View.VISIBLE : View.GONE);
    }
    private void setBusy(boolean value, String message) { busy=value; status.setText(message); updateButtons(); }
    private void error(String message) {
        if (isDestroyed()) return;
        setBusy(false, message);
    }

    private void showConnection() {
        LinearLayout form = new LinearLayout(this); form.setOrientation(LinearLayout.VERTICAL);
        form.setPadding(dp(24), dp(12), dp(24), dp(8));
        text(form, "Adresse affichée par le serveur sur le PC", 15, false);
        EditText address = new EditText(this); address.setSingleLine(true);
        address.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        address.setHint("http://192.168.1.10:8000"); address.setText(prefs.getString("url", ""));
        form.addView(address);
        text(form, "Code de connexion affiché sur le PC", 15, false);
        EditText code = new EditText(this); code.setSingleLine(true);
        code.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        code.setText(prefs.getString("token", "")); form.addView(code);
        text(form, "Le code change à chaque démarrage du serveur. Les photos sont envoyées uniquement au PC configuré.", 13, false);
        AlertDialog dialog = new AlertDialog.Builder(this).setTitle("Connexion au PC")
            .setView(form).setPositiveButton("Enregistrer et tester", null).setNegativeButton("Annuler", null).create();
        dialog.setOnShowListener(v -> dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(w -> {
            try {
                String url = address.getText().toString().trim();
                while (url.endsWith("/")) url = url.substring(0,url.length()-1);
                URI uri = new URI(url);
                if (!("http".equals(uri.getScheme()) || "https".equals(uri.getScheme())) || uri.getHost()==null
                        || uri.getUserInfo()!=null || uri.getQuery()!=null || uri.getFragment()!=null
                        || !(uri.getPath()==null || uri.getPath().isEmpty()))
                    throw new IllegalArgumentException("Utilisez une adresse comme http://192.168.1.10:8000");
                String token = code.getText().toString().trim();
                if (!token.matches("[A-Za-z0-9_-]{6,128}")) throw new IllegalArgumentException("Recopiez le code affiché sur le PC.");
                prefs.edit().putString("url",url).putString("token",token).apply();
                dialog.dismiss(); testConnection();
            } catch(Exception e) { address.setError(e.getMessage()); }
        }));
        dialog.show();
    }

    private void testConnection() {
        setBusy(true, "Connexion au PC…");
        executor.execute(() -> {
            try {
                JSONObject response = request("/health", null);
                if (!response.optBoolean("ready")) throw new Exception("Le modèle n’est pas encore prêt.");
                JSONObject translator = response.optJSONObject("translation");
                String translationInfo = translator == null ? "Utilisez le nouveau serveur darija." : translator.optString("message");
                String message = "PC connecté — " + response.getString("model") + " (" + response.getString("device") + ")\n" + translationInfo;
                runOnUiThread(() -> { if (!isDestroyed()) setBusy(false, message); });
            } catch(Exception e) { runOnUiThread(() -> error(networkMessage(e))); }
        });
    }

    private void capture() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        intent.putExtra(MediaStore.EXTRA_OUTPUT, PhotoProvider.PHOTO_URI);
        intent.setClipData(ClipData.newRawUri("Photo VizWiz", PhotoProvider.PHOTO_URI));
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
        try {
            // Retirer seulement l'ancienne capture temporaire de cette application.
            File file = new File(getCacheDir(), "capture.jpg");
            if (file.exists() && !file.delete()) throw new Exception("Impossible de préparer la caméra.");
            startActivityForResult(intent, CAMERA);
        } catch(Exception e) { error("Impossible d’ouvrir l’appareil photo. Essayez « Choisir une image »."); }
    }
    private void choose() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE); intent.setType("image/*");
        intent.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"image/jpeg", "image/png", "image/webp"});
        try { startActivityForResult(intent, GALLERY); }
        catch(Exception e) { error("Aucun sélecteur de photos disponible."); }
    }
    @Override protected void onActivityResult(int requestCode,int resultCode,Intent data) {
        super.onActivityResult(requestCode,resultCode,data);
        if (requestCode!=CAMERA && requestCode!=GALLERY) return;
        if (resultCode!=RESULT_OK) {
            if (requestCode==CAMERA) revokeUriPermission(PhotoProvider.PHOTO_URI,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
            status.setText("Sélection annulée. Vous pouvez reprendre une photo."); return;
        }
        Uri source = requestCode==CAMERA ? PhotoProvider.PHOTO_URI : data==null ? null : data.getData();
        if (source==null) { error("Aucune image reçue."); return; }
        setBusy(true, "Préparation de la photo…");
        executor.execute(() -> {
            File temporary = new File(getCacheDir(), "selected.tmp");
            try {
                try (InputStream input=getContentResolver().openInputStream(source);
                     OutputStream output=new FileOutputStream(temporary)) {
                    if (input==null) throw new Exception("Impossible de lire la photo.");
                    copy(input,output,LIMIT);
                }
                if (temporary.length()==0) throw new Exception("L’appareil photo a fourni une image vide.");
                Bitmap bitmap=previewBitmap(temporary);
                File file=new File(getCacheDir(),"selected.image");
                java.nio.file.Files.move(temporary.toPath(),file.toPath(),java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                runOnUiThread(() -> {
                    if (isDestroyed()) { bitmap.recycle(); return; }
                    stopAudio(); englishAudio=null; darijaAudio=null; selectedPhoto=file; caption=""; darijaCaption=""; translationProblem=""; renderCaption(); result.setText("Photo prête à être décrite.");
                    preview.setImageBitmap(bitmap); if (tts!=null) tts.stop();
                    setBusy(false,"Photo prête. Appuyez sur « Décrire la photo ».");
                });
            } catch(Exception e) { runOnUiThread(() -> error(e.getMessage())); }
            finally {
                if (temporary.exists()) temporary.delete();
                if (requestCode==CAMERA) revokeUriPermission(PhotoProvider.PHOTO_URI,
                        Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
            }
        });
    }

    private Bitmap previewBitmap(File file) throws Exception {
        BitmapFactory.Options options=new BitmapFactory.Options(); options.inJustDecodeBounds=true;
        BitmapFactory.decodeFile(file.getAbsolutePath(),options);
        if (options.outWidth<=0 || options.outHeight<=0) throw new Exception("Image illisible. Choisissez JPEG, PNG ou WebP.");
        options.inSampleSize=1;
        while (Math.max(options.outWidth,options.outHeight)/options.inSampleSize>1400) options.inSampleSize*=2;
        options.inJustDecodeBounds=false;
        Bitmap original=BitmapFactory.decodeFile(file.getAbsolutePath(),options);
        if (original==null) throw new Exception("Impossible d’afficher la photo.");
        Matrix matrix=new Matrix();
        try {
            int orientation=new ExifInterface(file.getAbsolutePath()).getAttributeInt(ExifInterface.TAG_ORIENTATION,1);
            switch (orientation) {
                case 2: matrix.setScale(-1,1); break;
                case 3: matrix.setRotate(180); break;
                case 4: matrix.setScale(1,-1); break;
                case 5: matrix.setRotate(90); matrix.postScale(-1,1); break;
                case 6: matrix.setRotate(90); break;
                case 7: matrix.setRotate(-90); matrix.postScale(-1,1); break;
                case 8: matrix.setRotate(-90); break;
            }
        } catch(Exception ignored) { /* Certains PNG n'ont pas de données EXIF. */ }
        Bitmap rotated=Bitmap.createBitmap(original,0,0,original.getWidth(),original.getHeight(),matrix,true);
        if (rotated!=original) original.recycle(); return rotated;
    }
    private void showPreview(File file) {
        try { preview.setImageBitmap(previewBitmap(file)); }
        catch(Exception e) { selectedPhoto=null; status.setText("Choisissez une nouvelle image."); }
    }

    private void describe() {
        if (prefs.getString("url", "").isEmpty() || prefs.getString("token", "").isEmpty()) { showConnection(); return; }
        if (selectedPhoto==null || busy) return;
        stopAudio(); englishAudio=null; darijaAudio=null; audioProblem=""; if (tts!=null) tts.stop(); caption=""; darijaCaption=""; translationProblem=""; renderCaption(); result.setText("Analyse en cours…");
        setBusy(true, "Le PC décrit la photo, puis demande la traduction et les deux audios à Gemini.");
        File image=selectedPhoto;
        executor.execute(() -> {
            try {
                JSONObject response=request("/caption",image);
                String answer=response.getString("caption").trim();
                if (answer.isEmpty()) throw new Exception("Le modèle n’a pas produit de description.");
                String translated = response.optString("darija", "");
                String translationError = response.optString("translation_error", translated.isEmpty() ? "Traduction absente. Vérifiez le serveur Gemini." : "");
                File en = saveAudio(response.optString("audio_en", ""), "english");
                File ar = saveAudio(response.optString("audio_darija", ""), "darija");
                String audioError = response.optString("audio_error", "");
                String duration=String.format(Locale.FRANCE,"Calcul : %.1f s · %s",response.getDouble("seconds"),response.getString("model"));
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    englishAudio=en; darijaAudio=ar; audioProblem=audioError;
                    caption=answer; darijaCaption=translated; translationProblem=translationError;
                    renderCaption(); refreshVoices(); details.setText(duration);
                    setBusy(false,"Description prête.");
                    if (active && automaticVoice.isChecked()) speak();
                });
            } catch(Exception e) {
                runOnUiThread(() -> { if (!isDestroyed()) { result.setText("Aucune nouvelle description."); error(networkMessage(e)); } });
            }
        });
    }

    private JSONObject request(String route,File image) throws Exception {
        String base=prefs.getString("url", ""), token=prefs.getString("token", "");
        HttpURLConnection connection=(HttpURLConnection)new URL(base+route).openConnection();
        try {
            connection.setConnectTimeout(10000); connection.setReadTimeout(240000);
            connection.setInstanceFollowRedirects(false); connection.setUseCaches(false);
            connection.setRequestProperty("X-API-Key",token);
            connection.setRequestProperty("Accept","application/json");
            if (image!=null) {
                connection.setRequestMethod("POST"); connection.setDoOutput(true);
                BitmapFactory.Options info = new BitmapFactory.Options();
                info.inJustDecodeBounds = true;
                BitmapFactory.decodeFile(image.getAbsolutePath(), info);
                connection.setRequestProperty("Content-Type", info.outMimeType != null ? info.outMimeType : "image/jpeg");
                // Octets originaux : pas de recompression ou réduction pour l'envoi.
                connection.setFixedLengthStreamingMode(image.length());
                try (InputStream input=new FileInputStream(image); OutputStream output=connection.getOutputStream()) { copy(input,output,LIMIT); }
            }
            int code=connection.getResponseCode();
            InputStream stream=code>=400 ? connection.getErrorStream() : connection.getInputStream();
            ByteArrayOutputStream bytes=new ByteArrayOutputStream();
            if (stream!=null) try (InputStream input=stream) { copy(input,bytes,10*1024*1024); }
            JSONObject data;
            try { data=new JSONObject(new String(bytes.toByteArray(),StandardCharsets.UTF_8)); }
            catch(Exception e) { throw new Exception("Réponse inattendue du PC. Vérifiez l’adresse et le port 8000."); }
            if (code!=200) throw new Exception(data.optString("error","Erreur du serveur : "+code));
            return data;
        } finally { connection.disconnect(); }
    }
    private static void copy(InputStream input,OutputStream output,long maximum) throws Exception {
        byte[] buffer=new byte[16384]; long total=0; int n;
        while ((n=input.read(buffer))!=-1) {
            total+=n; if (total>maximum) throw new Exception("Fichier trop volumineux. Maximum : 20 Mo par photo.");
            output.write(buffer,0,n);
        }
    }
    private String networkMessage(Exception e) {
        if (e instanceof SocketTimeoutException) return "Délai dépassé. Vérifiez le Wi-Fi et le PC ; le calcul peut continuer sur le serveur.";
        if (e instanceof java.net.ConnectException || e instanceof java.net.UnknownHostException || e instanceof java.net.NoRouteToHostException)
            return "PC inaccessible. Vérifiez l’adresse, le même Wi-Fi, le serveur ouvert et le pare-feu Windows.";
        return e.getMessage()==null ? "Connexion impossible. Vérifiez les réglages du PC." : e.getMessage();
    }
    private void renderCaption() {
        if (result == null || originalCaption == null) return;
        String value = darijaSelected ? darijaCaption : caption;
        result.setTextDirection(darijaSelected ? View.TEXT_DIRECTION_RTL : View.TEXT_DIRECTION_LTR);
        result.setText(value.isEmpty() ? (caption.isEmpty() ? "La description apparaîtra ici." : "Traduction darija indisponible. L’original reste affiché ci-dessous.") : value);
        originalCaption.setText(darijaSelected && !caption.isEmpty() ? "Original : " + caption : "");
        translationStatus.setText(!translationProblem.isEmpty() ? translationProblem :
                "Traduction Gemini : vérifiez le sens. Les exemples de départ sont à relire.");
    }
    private File saveAudio(String encoded, String language) throws Exception {
        if (encoded.isEmpty()) return null;
        byte[] bytes = android.util.Base64.decode(encoded, android.util.Base64.DEFAULT);
        if (bytes.length > 3*1024*1024 || bytes.length < 12) throw new Exception("Audio invalide.");
        File file = new File(getCacheDir(), "gemini_" + language + ".wav");
        try (java.io.FileOutputStream out = new java.io.FileOutputStream(file)) { out.write(bytes); }
        return file;
    }
    private void stopAudio() {
        if (player != null) { player.release(); player = null; }
    }
    private void refreshVoices() {
        File selected = darijaSelected ? darijaAudio : englishAudio;
        voiceReady = selected != null && selected.isFile();
        if (voiceStatus != null) voiceStatus.setText(voiceReady ? "Audio Gemini prêt. Choisissez la langue puis Réécouter." :
                (audioProblem.isEmpty() ? "Audio non disponible pour cette langue." : audioProblem));
        updateButtons();
    }
    private void speak() {
        refreshVoices();
        if (!voiceReady) return;
        stopAudio();
        try {
            player = new android.media.MediaPlayer();
            player.setDataSource((darijaSelected ? darijaAudio : englishAudio).getAbsolutePath());
            player.setOnPreparedListener(p -> { if (active) p.start(); });
            player.setOnCompletionListener(p -> stopAudio());
            player.setOnErrorListener((p, what, extra) -> {
                stopAudio(); voiceStatus.setText("Impossible de lire cet audio."); return true;
            });
            player.prepareAsync();
        } catch (Exception e) { stopAudio(); voiceStatus.setText("Lecture audio impossible."); }
    }
    @Override protected void onSaveInstanceState(Bundle state) { state.putString("caption",caption); state.putString("darija",darijaCaption); state.putString("translationProblem",translationProblem); super.onSaveInstanceState(state); }
    @Override protected void onStart() { super.onStart(); active=true; if (ttsReady) refreshVoices(); }
    @Override protected void onStop() { active=false; stopAudio(); if (tts!=null) tts.stop(); super.onStop(); }
    @Override protected void onDestroy() {
        if (tts!=null) { tts.stop(); tts.shutdown(); }
        stopAudio(); executor.shutdownNow(); super.onDestroy();
    }
}
