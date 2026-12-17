package fnn.net;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Random;

/**
 * The actor half of a stable-baselines3 MaskablePPO MLP policy, run by hand: VecNormalize input scaling, the hidden
 * layers, then one logit per choice of every action head. No Minecraft classes, so it also runs outside the game
 * (NetCheck). The file is written by tools/export_policy.py, the format is described there.
 */
public final class PolicyNet {
    public final String name;
    public final int obsDim;
    public final int[] heads;
    public final int nLogits;
    private final boolean relu;
    private final double clip;
    private final double[] mean;
    private final double[] std;      // sqrt(var + eps), in float64 like SB3
    private final int[] in;
    private final int[] out;
    private final float[][] weight;  // [layer][out * in], row major
    private final float[][] bias;
    private final int widest;

    private PolicyNet(String name, int obsDim, int[] heads, boolean relu, double clip, double[] mean, double[] std,
                      int[] in, int[] out, float[][] weight, float[][] bias) {
        this.name = name;
        this.obsDim = obsDim;
        this.heads = heads;
        int n = 0;
        for (int h : heads) {
            n += h;
        }
        this.nLogits = n;
        this.relu = relu;
        this.clip = clip;
        this.mean = mean;
        this.std = std;
        this.in = in;
        this.out = out;
        this.weight = weight;
        this.bias = bias;
        int w = obsDim;
        for (int o : out) {
            w = Math.max(w, o);
        }
        this.widest = w;
    }

    public static PolicyNet load(InputStream stream) throws IOException {
        byte[] all = new DataInputStream(stream).readAllBytes();
        ByteBuffer b = ByteBuffer.wrap(all).order(ByteOrder.LITTLE_ENDIAN);
        byte[] magic = new byte[8];
        b.get(magic);
        if (!new String(magic, StandardCharsets.US_ASCII).equals("PVPNET01")) {
            throw new IOException("not a PVPNET01 file");
        }
        byte[] nameBytes = new byte[b.getInt()];
        b.get(nameBytes);
        String name = new String(nameBytes, StandardCharsets.UTF_8);
        int obsDim = b.getInt();
        int[] heads = new int[b.getInt()];
        for (int i = 0; i < heads.length; i++) {
            heads[i] = b.getInt();
        }
        boolean relu = b.getInt() == 1;
        double clip = b.getDouble();
        double eps = b.getDouble();
        int layers = b.getInt();
        int[] in = new int[layers];
        int[] out = new int[layers];
        for (int l = 0; l < layers; l++) {
            in[l] = b.getInt();
            out[l] = b.getInt();
        }
        double[] mean = new double[obsDim];
        double[] std = new double[obsDim];
        for (int i = 0; i < obsDim; i++) {
            mean[i] = b.getDouble();
        }
        for (int i = 0; i < obsDim; i++) {
            std[i] = Math.sqrt(b.getDouble() + eps);
        }
        float[][] w = new float[layers][];
        float[][] bs = new float[layers][];
        for (int l = 0; l < layers; l++) {
            w[l] = new float[in[l] * out[l]];
            b.asFloatBuffer().get(w[l]);
            b.position(b.position() + 4 * w[l].length);
            bs[l] = new float[out[l]];
            b.asFloatBuffer().get(bs[l]);
            b.position(b.position() + 4 * bs[l].length);
        }
        if (b.remaining() != 0) {
            throw new IOException(b.remaining() + " bytes left over, the file does not match its header");
        }
        if (in[0] != obsDim) {
            throw new IOException("first layer takes " + in[0] + " inputs, the scaling has " + obsDim);
        }
        return new PolicyNet(name, obsDim, heads, relu, clip, mean, std, in, out, w, bs);
    }

    public int parameters() {
        int n = 0;
        for (int l = 0; l < in.length; l++) {
            n += weight[l].length + bias[l].length;
        }
        return n;
    }

    /** VecNormalize.normalize_obs: (x - mean) / sqrt(var + eps), clipped, worked in float64, stored as float32. */
    public void scale(float[] raw, float[] scaled) {
        for (int i = 0; i < obsDim; i++) {
            double v = (raw[i] - mean[i]) / std[i];
            scaled[i] = (float) Math.max(-clip, Math.min(clip, v));
        }
    }

    /** Raw observation in, one logit per choice of every head out (before any action mask). */
    public float[] logits(float[] raw) {
        float[] a = new float[widest];
        float[] c = new float[widest];
        scale(raw, a);
        int last = in.length - 1;
        for (int l = 0; l <= last; l++) {
            float[] w = weight[l];
            float[] bl = bias[l];
            int n = in[l];
            for (int o = 0; o < out[l]; o++) {
                double acc = bl[o];
                int row = o * n;
                for (int i = 0; i < n; i++) {
                    acc += (double) w[row + i] * a[i];
                }
                float v = (float) acc;
                if (l < last) {
                    v = relu ? Math.max(0f, v) : (float) Math.tanh(v);
                }
                c[o] = v;
            }
            float[] t = a;
            a = c;
            c = t;
        }
        float[] logits = new float[nLogits];
        System.arraycopy(a, 0, logits, 0, nLogits);
        return logits;
    }

    /** Per head, the choice with the highest logit among the allowed ones (mask null allows every choice). */
    public int[] argmax(float[] logits, boolean[] mask) {
        int[] act = new int[heads.length];
        int at = 0;
        for (int h = 0; h < heads.length; h++) {
            int best = -1;
            for (int k = 0; k < heads[h]; k++) {
                if (mask != null && !mask[at + k]) {
                    continue;
                }
                if (best < 0 || logits[at + k] > logits[at + best]) {
                    best = k;
                }
            }
            act[h] = Math.max(best, 0);
            at += heads[h];
        }
        return act;
    }

    /** Per head, a choice drawn from the softmax of the allowed logits, as MaskablePPO's predict(deterministic=False). */
    public int[] sample(float[] logits, boolean[] mask, Random rng) {
        int[] act = new int[heads.length];
        int at = 0;
        for (int h = 0; h < heads.length; h++) {
            double max = Double.NEGATIVE_INFINITY;
            for (int k = 0; k < heads[h]; k++) {
                if (mask == null || mask[at + k]) {
                    max = Math.max(max, logits[at + k]);
                }
            }
            double sum = 0;
            double[] p = new double[heads[h]];
            for (int k = 0; k < heads[h]; k++) {
                p[k] = (mask == null || mask[at + k]) ? Math.exp(logits[at + k] - max) : 0;
                sum += p[k];
            }
            double r = rng.nextDouble() * sum;
            int pick = heads[h] - 1;
            for (int k = 0; k < heads[h]; k++) {
                r -= p[k];
                if (r < 0 && p[k] > 0) {
                    pick = k;
                    break;
                }
            }
            act[h] = pick;
            at += heads[h];
        }
        return act;
    }
}
