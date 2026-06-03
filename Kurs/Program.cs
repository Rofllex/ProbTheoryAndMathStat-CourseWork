using System;
using System.Buffers;

namespace Kurs;

class Program
{
    static void Main(string[] args)
    {
        const int n = 500;
        const int B = 1000;
        const double trueMu = 0.0;

        double[] originalSample = new double[n];
        NormalDistribution.NextArray(originalSample, trueMu, 1.0d);

        EstimateAlgorithm(originalSample, "Выборочное среднее", Kurs.EstimateAlgorithm.CalculateSampleMean, B, trueMu);
        Console.WriteLine();
        EstimateAlgorithm(originalSample, "Оценка Ходжеса-Лемана", Kurs.EstimateAlgorithm.CalculateHodgesLehmann, B, trueMu);
    }

    /// <summary>
    /// Оценить алгоритм.
    /// </summary>
    /// <param name="originalSamples"></param>
    /// <param name="algorithmName"></param>
    /// <param name="algFn"></param>
    /// <param name="B"></param>
    /// <param name="trueMu"></param>
    static void EstimateAlgorithm(ReadOnlySpan<double> originalSamples, string algorithmName, EstimateDelegate algFn, int B, double trueMu)
    {

        double[] meanEstimates = BootstrapRunner.Run(originalSamples, algFn, B);

        var meanMetrics = MetricsCalculator.Estimate(meanEstimates, trueMu);

        Console.Write("Оценка '{0}'. N: {1}, B: {2}, mu: {3}", algorithmName, originalSamples.Length, B, trueMu);
        Console.WriteLine();

        Console.WriteLine($"Среднее: {meanMetrics.Mean}");
        Console.WriteLine($"Дисперсия: {meanMetrics.Variance}");
        Console.WriteLine($"Смещение {meanMetrics.Bias}");
        Console.WriteLine($"СКО: {meanMetrics.StandardDeviation}");
    }
}


/// <summary>
/// Метрики оценивания алгоритма.
/// </summary>
internal struct AlgorithmEstimateMetrics
{
    /// <summary>
    /// Среднее (центр кучности)
    /// </summary>
    public double Mean { get; set; }
    /// <summary>
    /// Смещение (систематическая ошибка)
    /// </summary>
    public double Bias { get; set; }
    /// <summary>
    /// Дисперсия (случайный разброс)
    /// </summary>
    public double Variance { get; set; }
    /// <summary>
    /// Среднеквадратичное отклонение
    /// </summary>
    public double StandardDeviation { get; set; }
}

internal delegate double EstimateDelegate(ReadOnlySpan<double> samples);

internal static class MetricsCalculator
{
    /// <summary>
    /// Метод оценивания алгоритма.
    /// </summary>
    /// <param name="samples">Полученные оценки алгоритма</param>
    /// <param name="trueTheta">Истинное значение(смещение)</param>
    /// <returns></returns>
    public static AlgorithmEstimateMetrics Estimate(ReadOnlySpan<double> samples, double trueTheta = 0.0d)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(samples.Length, 2);

        int B = samples.Length;

        double mean = Mean(samples);
        double bias = mean - trueTheta;

        double sumOfSquares = 0.0d;
        for (int i = 0; i < samples.Length; ++i)
        {
            double diff = samples[i] - mean;
            sumOfSquares += diff * diff;
        }

        double variance = sumOfSquares / (B - 1);
        double stdDev = Math.Sqrt(variance);

        return new AlgorithmEstimateMetrics
        {
            Mean = mean,
            Bias = bias,
            Variance = variance,
            StandardDeviation = stdDev
        };
    }

    /// <summary>
    /// Алгоритм подсчета среднего по заданному массиву.
    /// </summary>
    /// <param name="samples"></param>
    /// <returns></returns>
    private static double Mean(ReadOnlySpan<double> samples)
    {
        double result = 0.0d;
        for (var i = 0; i < samples.Length; ++i)
            result += samples[i];
        return result / (double)samples.Length;
    }
}

/// <summary>
/// 
/// </summary>
internal static class BootstrapRunner
{
    /// <summary>
    /// Алгоритм генерации данных бутстреп.
    /// <para>
    /// Размер <paramref name="resampled"/> должен соответствовать <paramref name="origin"/>
    /// </para>
    /// </summary>
    /// <param name="origin"></param>
    /// <param name="resampled"></param>
    /// <param name="rand"></param>
    /// <exception cref="ArgumentException"></exception>
    public static void GenerateBootstrapSamples(ReadOnlySpan<double> origin, Span<double> resampled, Random? rand = null)
    {
        if (origin.Length != resampled.Length)
            throw new ArgumentException($"Размер передаваемого буфера должен соответствовать '{nameof(origin)}'", nameof(resampled));
        rand ??= Random.Shared;
        for (var i = 0; i < origin.Length; ++i)
            resampled[i] = origin[rand.Next(0, origin.Length)];
    }

    /// <summary>
    /// Оценить набор данных методом Bootstrap.
    /// </summary>
    /// <param name="originalSample">Исходный набор данных</param>
    /// <param name="estimator">Функция оценки</param>
    /// <param name="B">Количество оценок, размер возвращаемого буфера соответствует данному параметру.</param>
    /// <returns></returns>
    public static unsafe double[] Run(ReadOnlySpan<double> originalSample, EstimateDelegate estimator, int B = 1000)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(B);

        // Оценки
        double[] bootstrapEstimates = new double[B];
        int originalSampleLength = originalSample.Length;

        fixed(double* pOriginalSample = originalSample)
        {
            IntPtr originalSamplePtr = (IntPtr)pOriginalSample;

            Parallel.For(0, bootstrapEstimates.Length, (i) =>
            {
                using var memoryOwn = MemoryPool<double>.Shared.Rent(originalSampleLength);
                var resampled = memoryOwn.Memory.Slice(0, originalSampleLength);

                var originalSampleSpan = new ReadOnlySpan<double>((double*)originalSamplePtr, originalSampleLength);

                GenerateBootstrapSamples(originalSampleSpan, resampled.Span);
                bootstrapEstimates[i] = estimator(resampled.Span);
            });
        }
        return bootstrapEstimates;
    }

    public static (double Lower, double Upper) GetConfidenceInterval(ReadOnlySpan<double> bootstrapEstimates, double alpha = 0.0d)
    {
        using var memOwn = MemoryPool<double>.Shared.Rent(bootstrapEstimates.Length);
        Memory<double> sorted = memOwn.Memory.Slice(0, bootstrapEstimates.Length);
        bootstrapEstimates.CopyTo(sorted.Span);
        sorted.Span.Sort();

        int lowerIndex = (int)Math.Floor(sorted.Length * (alpha / 2.0d));
        int upperIndex = (int)Math.Floor(sorted.Length * (1.0 - alpha / 2.0d));

        if (upperIndex >= sorted.Length)
            upperIndex = sorted.Length - 1;
        return (sorted.Span[lowerIndex], sorted.Span[upperIndex]);
    }
}

internal static class EstimateAlgorithm
{
    /// <summary>
    /// Алгоритм оценивания среднего.
    /// </summary>
    public static double CalculateSampleMean(ReadOnlySpan<double> samples)
    {
        double sum = 0;
        foreach (double sample in samples)
            sum += sample;
        return sum / (double)samples.Length;
    }

    /// <summary>
    /// Алгоритм оценивания Ходжеса-Лемана.
    /// </summary>
    public static double CalculateHodgesLehmann(ReadOnlySpan<double> samples)
    {
        if (samples.Length == 0)
            return 0.0d;

        int n = samples.Length;
        int pairsCount = n * (n + 1) / 2;
        double[] walshAverages = new double[pairsCount];
        int k = 0;
        for (int i = 0; i < n; ++i)
        {
            for (int j = i; j < n; ++j)
            {
                walshAverages[k++] = (samples[i] + samples[j]) / 2.0d;
            }
        }

        Array.Sort(walshAverages);
        if (pairsCount % 2 == 0)
        {
            return (walshAverages[pairsCount / 2 - 1] + walshAverages[pairsCount / 2]) / 2.0d;
        }
        else
        {
            return walshAverages[pairsCount / 2];
        }
    }
}


/// <summary>
/// Класс генерации нормального распределения.
/// </summary>
internal static class NormalDistribution
{
    /// <summary>
    /// Получить значение нормального распределения.
    /// </summary>
    /// <param name="mu">Смещение</param>
    /// <param name="sigma">Масштаб</param>
    public static double Next(double mu = 0.0, double sigma = 1.0, Random? rand = null)
        => NextCore(mu, sigma, rand ?? Random.Shared);
    /// <summary>
    /// Заполнить массив элементами из случайного распределения по заданным параметрам.
    /// </summary>
    /// <param name="mu">Смещение</param>
    /// <param name="sigma">Масштаб</param>
    public static void NextArray(Span<double> buffer, double mu = 0.0, double sigma = 1.0, Random? rand = null)
    {
        rand ??= new Random();
        for (var i = 0; i < buffer.Length; ++i)
            buffer[i] = NextCore(mu, sigma, rand);
    }

    private static double NextCore(double mu, double sigma, Random rand)
    {
        double u1 = 1.0 - rand.NextDouble();
        double u2 = 1.0 - rand.NextDouble();

        double z0 = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        return mu + z0 * sigma;
    }
}

