package ma.vizwiz.assistant;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import java.io.File;
import java.io.FileNotFoundException;

/** Partage uniquement capture.jpg avec l'application appareil photo choisie. */
public final class PhotoProvider extends ContentProvider {
    public static final Uri PHOTO_URI = Uri.parse("content://ma.vizwiz.assistant.photos/capture.jpg");

    @Override public boolean onCreate() { return true; }
    private File photo(Uri uri) {
        if (!PHOTO_URI.equals(uri)) throw new IllegalArgumentException("Photo inconnue");
        return new File(getContext().getCacheDir(), "capture.jpg");
    }
    @Override public String getType(Uri uri) { photo(uri); return "image/jpeg"; }
    @Override public ParcelFileDescriptor openFile(Uri uri, String mode) throws FileNotFoundException {
        File file = photo(uri);
        if (!mode.matches("r|w|wt|wa|rw|rwt")) throw new FileNotFoundException("Mode interdit");
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.parseMode(mode));
    }
    @Override public Cursor query(Uri uri, String[] projection, String selection, String[] args, String order) {
        File file = photo(uri);
        String[] columns = projection != null ? projection : new String[]{OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE};
        MatrixCursor cursor = new MatrixCursor(columns);
        Object[] values = new Object[columns.length];
        for (int i=0;i<columns.length;i++) {
            if (OpenableColumns.DISPLAY_NAME.equals(columns[i])) values[i] = "capture.jpg";
            if (OpenableColumns.SIZE.equals(columns[i])) values[i] = file.length();
        }
        cursor.addRow(values);
        return cursor;
    }
    @Override public Uri insert(Uri uri, ContentValues values) { throw new UnsupportedOperationException(); }
    @Override public int update(Uri uri, ContentValues values, String s, String[] a) { throw new UnsupportedOperationException(); }
    @Override public int delete(Uri uri, String s, String[] a) { throw new UnsupportedOperationException(); }
}
