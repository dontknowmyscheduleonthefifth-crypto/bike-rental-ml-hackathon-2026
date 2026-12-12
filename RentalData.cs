using System.Globalization;
using Microsoft.VisualBasic.FileIO;

internal sealed record Observation(
    string Id, int Day, int Hour, int Season, int Weekday, bool Holiday, bool Open,
    float[] Weather, int? Rentals)
{
    public bool Weekend => Weekday >= 5;
    public bool DayOff => Weekend || Holiday;
}

internal static class RentalData
{
    public const string Target = "Количество аренд";
    private static readonly string[] Seasons = ["Зима", "Весна", "Лето", "Осень"];
    private static readonly string[] Weekdays =
        ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"];

    public static Observation[] Load(string path, bool training)
    {
        using var csv = OpenCsv(path);
        string[] header = csv.ReadFields() ?? throw new InvalidDataException($"Empty CSV: {path}");
        var columns = header.Select((name, index) => (name, index))
            .ToDictionary(column => column.name, column => column.index, StringComparer.Ordinal);
        var rows = new List<Observation>();
        var ids = new HashSet<string>(StringComparer.Ordinal);

        while (!csv.EndOfData)
        {
            string[] fields = csv.ReadFields() ?? throw new InvalidDataException($"Malformed row: {path}");
            if (fields.Length != header.Length)
                throw new InvalidDataException($"Incorrect column count: {path}, line {csv.LineNumber - 1}.");

            string Field(string name) => fields[columns[name]];
            float Number(string name, float min, float max)
            {
                return float.TryParse(Field(name), NumberStyles.Float, CultureInfo.InvariantCulture, out float value)
                    && value >= min && value <= max ? value : float.NaN;
            }

            string id = Field("id");
            if (id.Length == 0 || !id.All(char.IsAsciiDigit) || !ids.Add(id))
                throw new InvalidDataException($"Invalid or duplicate id: {id}.");

            float kelvin = Number("Температура воздуха, К", 213.15f, 333.15f);
            float windKph = Number("Скорость ветра, км/ч", 0, 144);
            float temperature = Number("Температура воздуха, °C", -60, 60);
            float wind = Number("Скорость ветра, м/с", 0, 40);
            if (float.IsFinite(kelvin))
                temperature = (float)Math.Round(kelvin - 273.15, 1);
            if (float.IsFinite(windKph))
                wind = (float)Math.Round(windKph / 3.6, 1);

            rows.Add(new Observation(
                id, ParseInteger(Field("День наблюдения")), ParseInteger(Field("Час")),
                ParseCategory(Seasons, Field("Сезон")), ParseCategory(Weekdays, Field("День недели")),
                ParseFlag(Field("Праздничный день")), ParseFlag(Field("Работа велопроката")),
                [temperature, Number("Влажность, %", 0, 100), wind, Number("Видимость, м", 0, 20000),
                 Number("Температура точки росы, °C", -70, 60), Number("Солнечная радиация, МДж/м²", 0, 10),
                 Number("Количество осадков, мм", 0, 200), Number("Высота снежного покрова, см", 0, 100)],
                training ? ParseInteger(Field(Target)) : null));
        }

        return rows.ToArray();
    }

    public static Observation[] CleanTraining(IEnumerable<Observation> rows)
    {
        return rows.Where(row => row.Hour is >= 0 and < 24)
            .GroupBy(row => (row.Day, row.Hour))
            .OrderBy(group => group.Key.Day).ThenBy(group => group.Key.Hour)
            .Select(group =>
            {
                var ordered = group.OrderByDescending(row => row.Weather.Count(float.IsFinite))
                    .ToArray();
                var best = ordered[0];
                if (ordered.Any(row => (row.Season, row.Weekday, row.Holiday, row.Open) !=
                                       (best.Season, best.Weekday, best.Holiday, best.Open)))
                    throw new InvalidDataException($"Conflicting calendar for day {best.Day}, hour {best.Hour}.");
                if (ordered.Any(row => row.Rentals != best.Rentals))
                    throw new InvalidDataException($"Conflicting targets for day {best.Day}, hour {best.Hour}.");
                return best with
                {
                    Weather = Enumerable.Range(0, best.Weather.Length)
                        .Select(i => ordered.Select(row => row.Weather[i]).FirstOrDefault(float.IsFinite, float.NaN))
                        .ToArray()
                };
            }).ToArray();
    }

    public static string[] LoadTemplate(string path)
    {
        using var csv = OpenCsv(path);
        if (!(csv.ReadFields() ?? []).SequenceEqual(["id", Target]))
            throw new InvalidDataException("Unexpected submission template header.");

        var ids = new List<string>();
        while (!csv.EndOfData)
        {
            if (csv.ReadFields() is not [string id, _])
                throw new InvalidDataException("Unexpected submission template row.");
            ids.Add(id);
        }

        return ids.ToArray();
    }

    private static TextFieldParser OpenCsv(string path)
    {
        var csv = new TextFieldParser(path) { HasFieldsEnclosedInQuotes = true };
        csv.SetDelimiters(",");
        return csv;
    }

    private static int ParseInteger(string value) => int.Parse(value, CultureInfo.InvariantCulture);
    private static int ParseCategory(string[] choices, string value)
    {
        int index = Array.IndexOf(choices, value);
        return index >= 0 ? index : throw new InvalidDataException($"Unexpected category: {value}.");
    }

    private static bool ParseFlag(string value) => value switch
    {
        "Да" => true,
        "Нет" => false,
        _ => throw new InvalidDataException($"Unexpected flag: {value}.")
    };
}
