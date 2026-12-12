using System.Globalization;
using System.Text;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
try
{
    if (args.Length > 2)
        throw new ArgumentException("Usage: BikeRental [data-directory] [submission.csv]");

    string project = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
    string data = args.Length > 0 ? args[0] : Path.Combine(project, "Data");
    string output = Path.GetFullPath(args.Length > 1 ? args[1] : Path.Combine(project, "comparison", "csharp.csv"));

    var original = RentalData.Load(Path.Combine(data, "train.csv"), training: true);
    var training = RentalData.CleanTraining(original);
    var test = RentalData.Load(Path.Combine(data, "test.csv"), training: false);
    var template = RentalData.LoadTemplate(Path.Combine(data, "sample_submission.csv"));
    ValidateInputs(training, test, template);

    Console.WriteLine($"Train: {original.Length} raw rows, {training.Length} unique valid hours; test: {test.Length} rows.");
    var features = new RentalFeatures(training.Concat(test));
    var models = new[]
    {
        new ModelSpec("Basic L2", "regression", 1, false, 24, 24),
        new ModelSpec("Context L2", "regression", 1, true, 24, 24),
        new ModelSpec("Context L1", "regression_l1", 1, true, 24, 24),
        new ModelSpec("Context sqrt L2", "regression", 0.5, true, 31, 20)
    };

    var selected = Validate(training, features, models);
    var final = Predict(training, test, features, selected);
    WriteSubmission(output, test, template, final);
    Console.WriteLine($"Saved {test.Length} forecasts to {output}.");
    return 0;
}
catch (Exception error)
{
    Console.Error.WriteLine(error.Message);
    return 1;
}

static void ValidateInputs(Observation[] train, Observation[] test, string[] template)
{
    if (train.Length != 310 * 24 || train.Any(row => row.Day is < 1 or > 365 || row.Rentals is null or < 0)
        || train.GroupBy(row => row.Day).Any(g => g.Count() != 24))
        throw new InvalidDataException("Expected 310 complete training days with nonnegative counts.");
    if (train.Any(row => !row.Open && row.Rentals != 0))
        throw new InvalidDataException("The closure rule conflicts with the training data.");
    if (test.Length != 1320 || test.Any(row => row.Day is < 1 or > 365 || row.Hour is < 0 or > 23)
        || test.GroupBy(row => row.Day).Any(group => group.Count() != 24 || group.Select(row => row.Hour).Distinct().Count() != 24))
        throw new InvalidDataException("Expected 1,320 valid test hours grouped into complete days.");
    if (train.Select(row => row.Day).Intersect(test.Select(row => row.Day)).Any())
        throw new InvalidDataException("Train and test days overlap.");
    if (train.Select(row => row.Id).Intersect(test.Select(row => row.Id)).Any())
        throw new InvalidDataException("Train and test IDs overlap.");
    if (template.Length != test.Length || template.Distinct().Count() != test.Length || !test.Select(row => row.Id).ToHashSet().SetEquals(template))
        throw new InvalidDataException("The submission template IDs do not match test.csv.");
}

static Candidate Validate(Observation[] training, RentalFeatures features, ModelSpec[] models)
{
    const int foldCount = 5;
    int[] checkpoints = [300, 600, 1000];
    var folds = training.GroupBy(row => row.Day).Select(group => group.First())
        .GroupBy(row => row.Season)
        .SelectMany(season => season.OrderBy(row => DayHash(row.Day)).ThenBy(row => row.Day)
            .Select((row, i) => (row.Day, Fold: i % foldCount)))
        .ToDictionary(item => item.Day, item => item.Fold);

    var actual = training.Select(row => (double)row.Rentals!.Value).ToArray();
    var baseline = new double[training.Length];
    var candidates = models.SelectMany(model => checkpoints.Select(count =>
        new Candidate(model.Name + $" ({count})", [(model, count)], new double[training.Length]))).ToList();

    for (int fold = 0; fold < foldCount; fold++)
    {
        var fit = training.Where(row => folds[row.Day] != fold && row.Open).ToArray();
        int[] validationIndices = Enumerable.Range(0, training.Length)
            .Where(i => folds[training[i].Day] == fold && training[i].Open).ToArray();
        var validation = validationIndices.Select(i => training[i]).ToArray();
        var known = fit.GroupBy(row => (row.Season, row.Hour, row.DayOff))
            .ToDictionary(group => group.Key, group => RentalFeatures.Median(group.Select(row => (float)row.Rentals!.Value)));
        var fallback = fit.GroupBy(row => row.Hour)
            .ToDictionary(group => group.Key, group => RentalFeatures.Median(group.Select(row => (float)row.Rentals!.Value)));
        foreach (int i in validationIndices)
        {
            var row = training[i];
            baseline[i] = known.GetValueOrDefault((row.Season, row.Hour, row.DayOff), fallback[row.Hour]);
        }

        float[] labels = fit.Select(row => (float)row.Rentals!.Value).ToArray();
        foreach (var group in models.GroupBy(model => model.Context))
        {
            var fitMatrix = features.Build(fit, fit, group.Key);
            var validationMatrix = features.Build(validation, fit, group.Key);
            foreach (var model in group)
            {
                var predictions = LightGbm.FitPredict(model, fitMatrix, labels, validationMatrix, checkpoints);
                foreach (var candidate in candidates.Where(candidate => candidate.Members[0].Model == model))
                {
                    var values = predictions[candidate.Members[0].Trees];
                    for (int i = 0; i < validationIndices.Length; i++)
                        candidate.OutOfFold[validationIndices[i]] = values[i];
                }
            }
        }

        Console.WriteLine($"Fold {fold + 1}/{foldCount} complete.");
    }

    var bestByModel = models.Select(model => candidates.Where(candidate => candidate.Members[0].Model == model)
        .MinBy(candidate => Mae(actual, candidate.OutOfFold))!).ToArray();
    var context = bestByModel.Where(candidate => candidate.Members[0].Model.Context).ToArray();
    candidates.Add(new Candidate("Context ensemble",
        context.SelectMany(candidate => candidate.Members).ToArray(),
        Enumerable.Range(0, training.Length).Select(i => context.Average(candidate => candidate.OutOfFold[i]))
            .ToArray()));

    Console.WriteLine($"Baseline median: {Mae(actual, baseline):F4} MAE");
    foreach (var candidate in candidates)
        Console.WriteLine($"{candidate.Name}: {Mae(actual, candidate.OutOfFold):F4} MAE");

    var winner = candidates.MinBy(candidate => Mae(actual, candidate.OutOfFold))!;
    Console.WriteLine($"Selected {winner.Name}. Trees: {string.Join(", ", winner.Members.Select(member => member.Trees))}.");
    for (int fold = 0; fold < foldCount; fold++)
    {
        var indices = Enumerable.Range(0, training.Length).Where(i => folds[training[i].Day] == fold).ToArray();
        Console.WriteLine($"Selected fold {fold + 1}: {indices.Average(i => Math.Abs(actual[i] - winner.OutOfFold[i])):F4} MAE "
            + $"({indices.Length} hours).");
    }

    return winner;
}

static uint DayHash(int day)
{
    unchecked
    {
        uint value = (uint)(day + 2026);
        value = (value ^ (value >> 16)) * 0x7feb352d;
        value = (value ^ (value >> 15)) * 0x846ca68b;
        return value ^ (value >> 16);
    }
}

static double Mae(double[] actual, double[] predictions) =>
    actual.Select((value, i) => Math.Abs(value - predictions[i])).Average();

static double[] Predict(Observation[] train, Observation[] test, RentalFeatures features, Candidate selected)
{
    var fit = train.Where(row => row.Open).ToArray();
    var indices = Enumerable.Range(0, test.Length).Where(i => test[i].Open).ToArray();
    var queries = indices.Select(i => test[i]).ToArray();
    float[] labels = fit.Select(row => (float)row.Rentals!.Value).ToArray();
    var output = new double[test.Length];

    if (queries.Length == 0)
        return output;

    foreach (var group in selected.Members.GroupBy(member => member.Model.Context))
    {
        var fitMatrix = features.Build(fit, fit, group.Key);
        var queryMatrix = features.Build(queries, fit, group.Key);
        foreach (var (model, trees) in group)
        {
            var predictions = LightGbm.FitPredict(model, fitMatrix, labels, queryMatrix, [trees])[trees];
            for (int i = 0; i < indices.Length; i++)
                output[indices[i]] += predictions[i] / selected.Members.Length;
        }
    }

    return output;
}

static void WriteSubmission(string path, Observation[] test, string[] template, double[] predictions)
{
    if (predictions.Any(value => !double.IsFinite(value) || value < 0))
        throw new InvalidOperationException("The model produced a missing, infinite or negative prediction.");

    var values = test.Select((row, i) => (row.Id, Value: predictions[i]))
        .ToDictionary(item => item.Id, item => item.Value, StringComparer.Ordinal);
    Directory.CreateDirectory(Path.GetDirectoryName(path)!);
    string temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
    try
    {
        using (var csv = new StreamWriter(temp, append: false, new UTF8Encoding(false)) { NewLine = "\n" })
        {
            csv.WriteLine($"id,{RentalData.Target}");
            foreach (string id in template)
                csv.WriteLine($"{id},{values[id].ToString("0.000000", CultureInfo.InvariantCulture)}");
        }

        File.Move(temp, path, overwrite: true);
    }
    finally
    {
        File.Delete(temp);
    }
}

internal sealed record Candidate(string Name, (ModelSpec Model, int Trees)[] Members, double[] OutOfFold);
