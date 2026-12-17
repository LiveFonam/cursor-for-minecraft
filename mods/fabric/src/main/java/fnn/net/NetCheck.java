package fnn.net;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Checks the Java forward pass against the Python one on recorded observations, then times it.
 *
 *   java -cp build/classes/java/main fnn.net.NetCheck <model.bin> <vectors.bin>
 *
 * The vectors file (tools/export_policy.py) holds observations the live bot saw in real fights, the scaled inputs SB3
 * made of them and the logits the PyTorch policy computed.
 */
public final class NetCheck {
    public static void main(String[] args) throws IOException {
        PolicyNet net;
        try (FileInputStream in = new FileInputStream(args[0])) {
            net = PolicyNet.load(in);
        }
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(Path.of(args[1]))).order(ByteOrder.LITTLE_ENDIAN);
        byte[] magic = new byte[8];
        b.get(magic);
        int n = b.getInt();
        int dim = b.getInt();
        int nl = b.getInt();
        if (dim != net.obsDim || nl != net.nLogits) {
            throw new IOException("vectors are " + dim + " in, " + nl + " out, the net " + net.obsDim + " and " + net.nLogits);
        }
        float[][] raw = read(b, n, dim);
        float[][] scaledPy = read(b, n, dim);
        float[][] logitsPy = read(b, n, nl);

        double maxScale = 0;
        double maxLogit = 0;
        double sumLogit = 0;
        double maxProb = 0;
        int rowsAllAgree = 0;
        int[] headAgree = new int[net.heads.length];
        float[] scaled = new float[dim];
        for (int r = 0; r < n; r++) {
            net.scale(raw[r], scaled);
            for (int i = 0; i < dim; i++) {
                maxScale = Math.max(maxScale, Math.abs(scaled[i] - scaledPy[r][i]));
            }
            float[] lj = net.logits(raw[r]);
            for (int i = 0; i < nl; i++) {
                double d = Math.abs(lj[i] - logitsPy[r][i]);
                maxLogit = Math.max(maxLogit, d);
                sumLogit += d;
            }
            int[] aj = net.argmax(lj, null);
            int[] ap = net.argmax(logitsPy[r], null);
            boolean all = true;
            for (int h = 0; h < aj.length; h++) {
                if (aj[h] == ap[h]) {
                    headAgree[h]++;
                } else {
                    all = false;
                }
            }
            if (all) {
                rowsAllAgree++;
            }
            maxProb = Math.max(maxProb, maxProbDiff(net, lj, logitsPy[r]));
        }
        System.out.printf("%s: %d recorded observations, %d inputs, %d logits in %d heads, %d actor parameters%n",
            net.name, n, dim, nl, net.heads.length, net.parameters());
        System.out.printf("  input scaling   max abs difference %.3g%n", maxScale);
        System.out.printf("  logits          max abs difference %.3g, mean %.3g%n", maxLogit, sumLogit / ((double) n * nl));
        System.out.printf("  probabilities   max abs difference %.3g%n", maxProb);
        StringBuilder heads = new StringBuilder();
        for (int h = 0; h < headAgree.length; h++) {
            heads.append(h == 0 ? "" : " ").append(headAgree[h]);
        }
        System.out.printf("  argmax          %d of %d rows agree on all %d heads (per head: %s)%n", rowsAllAgree, n, net.heads.length, heads);

        // cost per decision, one observation at a time as the bot would run it
        for (int w = 0; w < 20000; w++) {
            net.logits(raw[w % n]);
        }
        int reps = 50000;
        long t0 = System.nanoTime();
        float sink = 0;
        for (int i = 0; i < reps; i++) {
            sink += net.logits(raw[i % n])[0];
        }
        double us = (System.nanoTime() - t0) / 1000.0 / reps;
        System.out.printf("  cost            %.1f us per decision (scaling plus forward pass, one thread, %d reps, sink %.1f)%n", us, reps, sink);
    }

    private static double maxProbDiff(PolicyNet net, float[] a, float[] b) {
        double max = 0;
        int at = 0;
        for (int h : net.heads) {
            double[] pa = softmax(a, at, h);
            double[] pb = softmax(b, at, h);
            for (int k = 0; k < h; k++) {
                max = Math.max(max, Math.abs(pa[k] - pb[k]));
            }
            at += h;
        }
        return max;
    }

    private static double[] softmax(float[] z, int at, int n) {
        double m = Double.NEGATIVE_INFINITY;
        for (int k = 0; k < n; k++) {
            m = Math.max(m, z[at + k]);
        }
        double s = 0;
        double[] p = new double[n];
        for (int k = 0; k < n; k++) {
            p[k] = Math.exp(z[at + k] - m);
            s += p[k];
        }
        for (int k = 0; k < n; k++) {
            p[k] /= s;
        }
        return p;
    }

    private static float[][] read(ByteBuffer b, int rows, int cols) {
        float[][] out = new float[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                out[r][c] = b.getFloat();
            }
        }
        return out;
    }
}
