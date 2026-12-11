internal sealed class RentalFeatures(IEnumerable<Observation> rows)
{
    private readonly Dictionary<int, DayWeather> days = rows.GroupBy(row => row.Day)
        .ToDictionary(group => group.Key, group => new DayWeather(group));

    public float[][] Build(Observation[] queries, Observation[] labeled, bool includeContext)
    {
        var references = labeled.Where(row => row.Open).GroupBy(row => row.Hour)
            .ToDictionary(group => group.Key, group => group.ToArray());
        return queries.Select(row =>
        {
            var day = days[row.Day];
            double annualAngle = 2 * Math.PI * (row.Day - 1) / 365.25;
            double hourAngle = 2 * Math.PI * row.Hour / 24;
            var features = new List<float>
            {
                row.Hour, (float)Math.Sin(hourAngle), (float)Math.Cos(hourAngle),
                row.Day, (float)Math.Sin(annualAngle), (float)Math.Cos(annualAngle),
                row.Season, row.Weekday, row.Weekend ? 1 : 0, row.Holiday ? 1 : 0, row.DayOff ? 1 : 0
            };
            features.AddRange(row.Weather);
            if (!includeContext)
                return features.ToArray();

            features.AddRange(day.Summary);
            features.AddRange(day.Around(row.Hour));
            features.AddRange(NeighborDemand(row, references[row.Hour], day));
            return features.ToArray();
        }).ToArray();
    }

    private float[] NeighborDemand(Observation row, Observation[] candidates, DayWeather day)
    {
        // Every candidate is from the labeled partition. The query day is always excluded.
        var closestWeather = new List<(double Distance, int Day, int Rentals)>();
        double weightedNearby = 0, totalWeight = 0;
        foreach (var other in candidates)
        {
            if (other.Day == row.Day || other.DayOff != row.DayOff)
                continue;

            int daysApart = Math.Abs(row.Day - other.Day);
            int circularDays = Math.Min(daysApart, 365 - daysApart);
            var otherDay = days[other.Day];
            double distance = Square(circularDays / 48d)
                + Difference(row.Weather[0], other.Weather[0], 5)
                + Difference(row.Weather[1], other.Weather[1], 28)
                + Difference(row.Weather[5], other.Weather[5], 1.4)
                + RainMismatch(row.Weather[6], other.Weather[6])
                + Difference(day.Summary[0], otherDay.Summary[0], 10)
                + 0.3 * Difference(day.Summary[5], otherDay.Summary[5], 1)
                + (row.Weekday == other.Weekday ? 0 : 0.25);
            int rentals = other.Rentals!.Value;
            closestWeather.Add((distance, other.Day, rentals));

            if (daysApart <= 21)
            {
                double weight = 1d / (2 + daysApart);
                weightedNearby += weight * rentals;
                totalWeight += weight;
            }
        }

        var nearest = closestWeather.OrderBy(other => other.Distance).ThenBy(other => other.Day)
            .Take(16).ToArray();
        return
        [
            totalWeight > 0 ? (float)(weightedNearby / totalWeight) : float.NaN,
            Median(nearest.Take(5).Select(other => (float)other.Rentals)),
            Median(nearest.Select(other => (float)other.Rentals))
        ];
    }

    private static double Square(double value) => value * value;
    private static double Difference(float a, float b, double scale) =>
        float.IsFinite(a) && float.IsFinite(b) ? Math.Min(Square((a - b) / scale), 9) : 1;

    private static int RainMismatch(float a, float b) =>
        float.IsFinite(a) && float.IsFinite(b) && (a > 0) != (b > 0) ? 2 : 0;

    public static float Median(IEnumerable<float> values)
    {
        float[] sorted = values.Order().ToArray();
        int mid = sorted.Length / 2;
        if (sorted.Length == 0)
            return float.NaN;
        return sorted.Length % 2 == 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
    }

    private sealed class DayWeather
    {
        private readonly Observation?[] hours = new Observation?[24];
        public float[] Summary { get; }

        public DayWeather(IEnumerable<Observation> observations)
        {
            foreach (var row in observations)
                hours[row.Hour] = row;

            float[] temperature = Collect(0);
            float[] humidity = Collect(1);
            float[] solar = Collect(5);
            float[] rain = Collect(6);
            Summary =
            [
                Mean(temperature), temperature.DefaultIfEmpty(float.NaN).Min(),
                temperature.DefaultIfEmpty(float.NaN).Max(), Mean(humidity), Mean(solar),
                rain.Length == 0 ? float.NaN : (float)rain.Count(value => value > 0) / rain.Length,
                rain.Length == 0 ? float.NaN : (float)Math.Log(1 + rain.Sum())
            ];
        }

        public IEnumerable<float> Around(int hour)
        {
            foreach (int offset in new[] { -2, -1, 1, 2 })
            {
                int neighbor = hour + offset;
                var weather = neighbor is >= 0 and < 24 ? hours[neighbor]?.Weather : null;
                yield return weather?[0] ?? float.NaN;
                yield return weather?[5] ?? float.NaN;
                yield return weather?[6] ?? float.NaN;
            }
        }

        private float[] Collect(int feature) => hours.OfType<Observation>()
            .Select(row => row.Weather[feature]).Where(float.IsFinite).ToArray();

        private static float Mean(float[] values) => values.Length == 0 ? float.NaN : values.Average();
    }
}
