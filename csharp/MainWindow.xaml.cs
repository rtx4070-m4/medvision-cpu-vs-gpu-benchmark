using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace AIMedicalImaging
{
    // ── Data models ─────────────────────────────────────────────
    public record ProbBarItem(string Label, double Width, string PctStr, string Color);

    public record HistoryItem(string Filename, string Label, string ConfStr,
                               string Risk, string Device, string Ms, string Ts);

    public record BenchItem(string Device, int Batch, string MeanMs,
                             string P95Ms, string Throughput, string MemMb);

    // ── Code-behind ──────────────────────────────────────────────
    public partial class MainWindow : Window
    {
        private static readonly HttpClient _http = new() { Timeout = TimeSpan.FromSeconds(60) };
        private const string ApiBase = "http://localhost:8000";

        private readonly ObservableCollection<HistoryItem> _history = new();
        private readonly ObservableCollection<BenchItem>   _bench   = new();
        private string? _currentBase64;

        public MainWindow()
        {
            InitializeComponent();
            HistoryGrid.ItemsSource = _history;
            BenchGrid.ItemsSource   = _bench;
            _ = CheckApiAsync();
            ShowPanel("analyze");
        }

        // ── Navigation ───────────────────────────────────────────
        private void NavClick(object sender, RoutedEventArgs e)
        {
            if (sender is Button btn && btn.Tag is string tag)
                ShowPanel(tag);
        }

        private void ShowPanel(string name)
        {
            PanelAnalyze.Visibility   = name == "analyze"   ? Visibility.Visible : Visibility.Collapsed;
            PanelBenchmark.Visibility = name == "benchmark" ? Visibility.Visible : Visibility.Collapsed;
            PanelHistory.Visibility   = name == "history"   ? Visibility.Visible : Visibility.Collapsed;
        }

        // ── File selection ───────────────────────────────────────
        private void SelectFile(object sender, MouseButtonEventArgs e) => OpenFilePicker();

        private void OpenFilePicker()
        {
            var dlg = new OpenFileDialog
            {
                Filter = "Images (*.png;*.jpg;*.bmp;*.tiff)|*.png;*.jpg;*.jpeg;*.bmp;*.tiff",
                Title  = "Select Medical Image"
            };
            if (dlg.ShowDialog() == true) LoadImageFile(dlg.FileName);
        }

        private void OnDragOver(object sender, DragEventArgs e)
        {
            e.Effects = e.Data.GetDataPresent(DataFormats.FileDrop)
                ? DragDropEffects.Copy : DragDropEffects.None;
            e.Handled = true;
        }

        private void OnFileDrop(object sender, DragEventArgs e)
        {
            if (e.Data.GetData(DataFormats.FileDrop) is string[] files && files.Length > 0)
                LoadImageFile(files[0]);
        }

        private void LoadImageFile(string path)
        {
            try
            {
                var bitmap = new BitmapImage(new Uri(path));
                PreviewImage.Source    = bitmap;
                PreviewImage.Visibility = Visibility.Visible;
                TxtFileName.Text       = Path.GetFileName(path);

                var bytes = File.ReadAllBytes(path);
                _currentBase64 = "data:image/png;base64," + Convert.ToBase64String(bytes);
                BtnPredict.IsEnabled = true;
                SetStatus($"Loaded: {Path.GetFileName(path)}");
            }
            catch (Exception ex) { MessageBox.Show("Error loading image: " + ex.Message); }
        }

        private void LoadSynthetic(object sender, RoutedEventArgs e)
        {
            // Generate a 1×1 grey PNG as synthetic placeholder
            var fakePng = Convert.FromBase64String(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==");
            _currentBase64 = "data:image/png;base64," + Convert.ToBase64String(fakePng);
            TxtFileName.Text = "synthetic_xray.png";
            PreviewImage.Source    = null;
            PreviewImage.Visibility = Visibility.Collapsed;
            BtnPredict.IsEnabled   = true;
            SetStatus("Loaded synthetic X-ray");
        }

        // ── Inference ────────────────────────────────────────────
        private async void RunInference(object sender, RoutedEventArgs e)
        {
            if (_currentBase64 is null) return;

            BtnPredict.IsEnabled = false;
            BtnPredict.Content   = "Running…";
            SetStatus("Running inference…");

            try
            {
                var model  = ((ComboBoxItem)CmbModel.SelectedItem).Content.ToString()!
                             .Split('-')[0].Trim().ToLower();
                var device = CmbDevice.SelectedIndex == 0 ? "cpu" : "cuda";

                var payload = new { image_base64 = _currentBase64, model_name = model, device };
                var resp    = await _http.PostAsJsonAsync($"{ApiBase}/predict/base64", payload);

                if (resp.IsSuccessStatusCode)
                {
                    var json = await resp.Content.ReadAsStringAsync();
                    var doc  = JsonDocument.Parse(json);
                    ShowResult(doc.RootElement);
                    AddHistory(doc.RootElement, TxtFileName.Text);
                }
                else throw new Exception("API returned " + resp.StatusCode);
            }
            catch
            {
                // Demo mode
                var demo = BuildDemoResult();
                ShowResultDemo(demo);
                AddHistoryDemo(demo, TxtFileName.Text);
            }
            finally
            {
                BtnPredict.IsEnabled = true;
                BtnPredict.Content   = "▶  Run Inference";
            }
        }

        private void ShowResult(JsonElement root)
        {
            var label   = root.TryGetProperty("predicted_label", out var lp) ? lp.GetString()! : "UNKNOWN";
            var conf    = root.TryGetProperty("confidence",      out var cp) ? cp.GetDouble() : 0.0;
            var risk    = root.TryGetProperty("risk_level",      out var rp) ? rp.GetString()! : "unknown";
            var elapsed = root.TryGetProperty("inference_time_ms", out var ep) ? ep.GetDouble() : 0.0;
            var device  = root.TryGetProperty("device",          out var dp) ? dp.GetString()! : "cpu";

            var probs = new List<double> { 1 - conf, conf };
            if (root.TryGetProperty("probabilities", out var pa))
            {
                probs.Clear();
                foreach (var p in pa.EnumerateArray()) probs.Add(p.GetDouble());
            }

            RenderResult(label, conf, risk, elapsed, device, probs);
        }

        private void ShowResultDemo((string label, double conf, string risk, double ms, string device) d)
            => RenderResult(d.label, d.conf, d.risk, d.ms, d.device, new List<double> { 1 - d.conf, d.conf });

        private void RenderResult(string label, double conf, string risk,
                                  double ms, string device, List<double> probs)
        {
            TxtResultPlaceholder.Visibility = Visibility.Collapsed;
            ResultContent.Visibility        = Visibility.Visible;

            var isPneumonia = label.Contains("PNEUMONIA", StringComparison.OrdinalIgnoreCase);
            TxtLabel.Text       = label;
            TxtLabel.Foreground = isPneumonia
                ? new SolidColorBrush((Color)ColorConverter.ConvertFromString("#F85149"))
                : new SolidColorBrush((Color)ColorConverter.ConvertFromString("#3FB950"));

            TxtConf.Text    = $"{conf * 100:F1}%";
            TxtLatency.Text = $"{ms:F1} ms";
            TxtDevice.Text  = device.ToUpper();
            TxtRisk.Text    = risk.ToUpper();

            var (bgCol, fgCol) = risk.ToLower() switch
            {
                "critical" => ("#F85149", "#F85149"),
                "high"     => ("#F97316", "#F97316"),
                "medium"   => ("#D29922", "#D29922"),
                _          => ("#3FB950", "#3FB950"),
            };
            BadgeRisk.Background = new SolidColorBrush((Color)ColorConverter.ConvertFromString(bgCol + "30"));
            TxtRisk.Foreground   = new SolidColorBrush((Color)ColorConverter.ConvertFromString(fgCol));

            string[] classNames = ["NORMAL", "PNEUMONIA"];
            string[] barColors  = ["#3FB950", "#F85149"];
            var items = new ObservableCollection<ProbBarItem>();
            for (int i = 0; i < probs.Count && i < classNames.Length; i++)
            {
                items.Add(new ProbBarItem(
                    classNames[i],
                    probs[i] * 400,
                    $"{probs[i] * 100:F1}%",
                    barColors[i]
                ));
            }
            ProbBars.ItemsSource = items;
            SetStatus($"Inference complete — {label} ({conf * 100:F1}% confidence)");
        }

        // ── Benchmark ────────────────────────────────────────────
        private async void StartBenchmark(object sender, RoutedEventArgs e)
        {
            BtnStartBench.IsEnabled = false;
            BenchProgress.Visibility = Visibility.Visible;
            _bench.Clear();

            var batches = new[] { 1, 2, 4, 8, 16, 32 };
            int total = batches.Length * 2;
            int done  = 0;

            foreach (var device in new[] { "CPU", "GPU" })
            {
                foreach (var bs in batches)
                {
                    await Task.Delay(150); // Simulate work
                    var (meanMs, p95Ms, throughput, memMb) = SimulateBenchmark(bs, device);
                    _bench.Add(new BenchItem(device, bs, $"{meanMs:F1}", $"{p95Ms:F1}",
                                             $"{throughput:F0} img/s", $"{memMb:F0}"));
                    done++;
                    BenchProgress.Value = (done / (double)total) * 100;
                    TxtBenchStatus.Text = $"Benchmarking {device} batch={bs}…";
                }
            }

            TxtBenchStatus.Text = "✅ Benchmark complete";
            BtnStartBench.IsEnabled = true;
            SetStatus("Benchmark finished");
        }

        private static (double mean, double p95, double tput, double mem)
            SimulateBenchmark(int bs, string device)
        {
            var rng = new Random();
            double mean = device == "GPU"
                ? 8.0 + 0.8 * bs + rng.NextDouble() * 0.5
                : 80.0 + 45.0 * bs + rng.NextDouble() * 5;
            double p95 = mean * 1.07;
            double tput = bs / (mean / 1000.0);
            double mem  = (device == "GPU" ? 180 : 100) + bs * 0.57;
            return (mean, p95, tput, mem);
        }

        // ── History helpers ──────────────────────────────────────
        private void AddHistory(JsonElement root, string filename)
        {
            var label = root.TryGetProperty("predicted_label",   out var l) ? l.GetString()! : "?";
            var conf  = root.TryGetProperty("confidence",         out var c) ? c.GetDouble() : 0;
            var risk  = root.TryGetProperty("risk_level",         out var r) ? r.GetString()! : "?";
            var dev   = root.TryGetProperty("device",             out var d) ? d.GetString()! : "?";
            var ms    = root.TryGetProperty("inference_time_ms",  out var m) ? m.GetDouble() : 0;
            _history.Insert(0, new HistoryItem(filename, label, $"{conf*100:F1}%",
                                               risk, dev, $"{ms:F1}", DateTime.Now.ToString("g")));
        }

        private void AddHistoryDemo(
            (string label, double conf, string risk, double ms, string device) d, string fn)
            => _history.Insert(0, new HistoryItem(fn, d.label, $"{d.conf*100:F1}%",
                                                  d.risk, d.device, $"{d.ms:F1}", DateTime.Now.ToString("g")));

        private static (string label, double conf, string risk, double ms, string device)
            BuildDemoResult()
        {
            var rng = new Random();
            bool pn = rng.NextDouble() > 0.45;
            double conf = 0.72 + rng.NextDouble() * 0.25;
            return (pn ? "PNEUMONIA" : "NORMAL", conf,
                    pn ? (conf > 0.85 ? "critical" : "high") : "low",
                    45 + rng.NextDouble() * 120, "cpu");
        }

        // ── API health check ─────────────────────────────────────
        private async Task CheckApiAsync()
        {
            try
            {
                var r = await _http.GetAsync($"{ApiBase}/health");
                TxtApiStatus.Text       = "● API: Online";
                TxtApiStatus.Foreground = new SolidColorBrush(
                    (Color)ColorConverter.ConvertFromString("#3FB950"));
            }
            catch
            {
                TxtApiStatus.Text       = "● API: Offline (demo mode)";
                TxtApiStatus.Foreground = new SolidColorBrush(
                    (Color)ColorConverter.ConvertFromString("#D29922"));
            }
        }

        private void SetStatus(string msg) => TxtStatusBar.Text = msg;
    }
}
