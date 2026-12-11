using System.Runtime.InteropServices;

internal sealed record ModelSpec(string Name, string Loss, double LabelPower, bool Context, int Leaves, int MinLeaf);

internal static class LightGbm
{
    private const string Library = "lib_lightgbm";
    private const int Float32 = 0;
    private const int RowMajor = 1;
    private const int NormalPrediction = 0;
    private const string Common = "verbosity=-1 num_threads=2 deterministic=true force_col_wise=true seed=2026 "
        + "max_bin=127 feature_fraction=0.90 learning_rate=0.035 lambda_l2=2";

    public static Dictionary<int, double[]> FitPredict(
        ModelSpec spec, float[][] input, float[] targets, float[][] queries, int[] checkpoints)
    {
        int features = input[0].Length;
        float[] training = input.SelectMany(row => row).ToArray();
        float[] query = queries.SelectMany(row => row).ToArray();
        float[] labels = targets.Select(y => (float)Math.Pow(y, spec.LabelPower)).ToArray();
        string parameters = $"{Common} objective={spec.Loss} num_leaves={spec.Leaves} min_data_in_leaf={spec.MinLeaf}";
        var snapshots = new Dictionary<int, double[]>();
        nint dataset = 0, booster = 0;

        try
        {
            Check(LGBM_DatasetCreateFromMat(training, Float32, input.Length, features, RowMajor, parameters, 0,
                out dataset));
            Check(LGBM_DatasetSetField(dataset, "label", labels, labels.Length, Float32));
            Check(LGBM_BoosterCreate(dataset, parameters, out booster));

            int fitted = 0;
            bool finished = false;
            foreach (int checkpoint in checkpoints.Order())
            {
                while (fitted < checkpoint && !finished)
                {
                    Check(LGBM_BoosterUpdateOneIter(booster, out int status));
                    fitted++;
                    finished = status != 0;
                }

                var predictions = new double[queries.Length];
                Check(LGBM_BoosterPredictForMat(booster, query, Float32, queries.Length, features, RowMajor,
                    NormalPrediction, 0, fitted, "num_threads=2", out long count, predictions));
                if (count != predictions.Length)
                    throw new InvalidOperationException("LightGBM returned an unexpected number of predictions.");

                for (int i = 0; i < predictions.Length; i++)
                    predictions[i] = Math.Pow(Math.Max(0, predictions[i]), 1 / spec.LabelPower);

                snapshots.Add(checkpoint, predictions);
            }

            return snapshots;
        }
        finally
        {
            if (booster != 0)
                LGBM_BoosterFree(booster);
            if (dataset != 0)
                LGBM_DatasetFree(dataset);
        }
    }

    private static void Check(int status)
    {
        if (status != 0)
            throw new InvalidOperationException(Marshal.PtrToStringUTF8(LGBM_GetLastError()));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern nint LGBM_GetLastError();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int LGBM_DatasetCreateFromMat(float[] data, int dataType, int rows, int columns,
        int rowMajor, [MarshalAs(UnmanagedType.LPUTF8Str)] string parameters, nint reference, out nint dataset);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int LGBM_DatasetSetField(nint dataset, [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        float[] data, int count, int dataType);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int LGBM_BoosterCreate(nint dataset, [MarshalAs(UnmanagedType.LPUTF8Str)] string parameters,
        out nint booster);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int LGBM_BoosterUpdateOneIter(nint booster, out int finished);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int LGBM_BoosterPredictForMat(nint booster, float[] data, int dataType, int rows, int columns,
        int rowMajor, int predictionType, int startIteration, int iterations,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string parameters, out long count, [Out] double[] result);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int LGBM_BoosterFree(nint booster);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int LGBM_DatasetFree(nint dataset);
}
