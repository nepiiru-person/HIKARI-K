using Microsoft.Win32;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;

namespace Hikari.Desktop;

public sealed class ProfileVm
{
    public string Name { get; set; } = "";
    public string Title { get; set; } = "";
    public string Sub { get; set; } = "";
    public string Badge { get; set; } = "";
    public Brush DotBrush { get; set; } = Brushes.Gray;
    public Brush TitleBrush { get; set; } = Brushes.White;
    public Brush BadgeBg { get; set; } = Brushes.Transparent;
    public Brush BadgeFg { get; set; } = Brushes.Gray;
}

public sealed class StepVm
{
    public string Header { get; set; } = "";
    public string Args { get; set; } = "";
    public string Obs { get; set; } = "";
}

public sealed class CtxOption
{
    public int Value { get; set; }
    public string Text { get; set; } = "";
    public override string ToString() => Text;
}

public partial class MainWindow : Window
{
    private sealed class ProfileDto
    {
        public string Name = "", Model = "", Quant = "", License = "", Note = "", Repo = "";
        public bool Available, Downloadable, Vision;
        public int Ctx;
        public double SizeGb, MissingGb;
    }

    private readonly ApiClient _api = new();
    private readonly Sidecar _sidecar = new();
    private readonly ObservableCollection<ProfileVm> _modelItems = new();
    private readonly ObservableCollection<StepVm> _stepItems = new();
    private readonly List<(string role, object content)> _history = new();
    private readonly DispatcherTimer _statusTimer = new();
    private readonly DispatcherTimer _agentTimer = new();
    private readonly List<ProfileDto> _profiles = new();
    private ProfileDto? _selected;
    private string? _agentId;
    private string _loadedProfile = "";
    private bool _serverRunning, _serverManaged, _serverStarting, _busy, _refreshing, _sidecarReady, _suppressSelection;
    private int _lastPromptTokens;
    private string _lastAgentStatus = "";
    private string _downloadId = "", _downloadProfile = "", _downloadStatus = "", _downloadCurrent = "", _downloadError = "";
    private string _notifiedDownloadId = "";
    private double _downloadPct, _downloadBytes, _downloadTotal;
    private int _openaiPort;
    private bool _apiPortInitialized;
    private string? _attachedImageDataUrl;
    private string _attachedImageName = "";

    public MainWindow()
    {
        InitializeComponent();
        ModelList.ItemsSource = _modelItems;
        AgentStepsList.ItemsSource = _stepItems;
        _statusTimer.Interval = TimeSpan.FromSeconds(2);
        _statusTimer.Tick += async (_, _) => await RefreshStatusAsync();
        _agentTimer.Interval = TimeSpan.FromMilliseconds(1200);
        _agentTimer.Tick += async (_, _) => await PollAgentAsync();
        ShowView("chat");
    }

    // ---------- brushes / small helpers ----------
    private static Brush Br(string hex)
    {
        var c = (Color)ColorConverter.ConvertFromString(hex)!;
        var b = new SolidColorBrush(c);
        b.Freeze();
        return b;
    }

    private static readonly Brush MutedBrush = Br("#8B93A7");
    private static readonly Brush TextBrush = Br("#E6EAF2");
    private static readonly Brush AccentBrush = Br("#A78BFA");
    private static readonly Brush GreenBrush = Br("#22C55E");
    private static readonly Brush YellowBrush = Br("#F59E0B");
    private static readonly Brush DimBrush = Br("#5F687B");

    private static string JStr(JsonElement e, string name, string def = "")
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? def : def;
    private static bool JBool(JsonElement e, string name)
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.True;
    private static int JInt(JsonElement e, string name, int def = 0)
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out var i) ? i : def;
    private static double JDouble(JsonElement e, string name, double def = 0)
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out var d) ? d : def;

    private static int ParseInt(string text, int def, int min, int max)
        => int.TryParse(text.Trim(), out var n) ? Math.Clamp(n, min, max) : def;

    private static string PrettyName(string name) => name switch
    {
        "qwen35-4b" => "Qwen3.5-4B",
        "ornith-15-9b" => "Ornith 1.5 9B · 163k",
        "gemma4-12b" => "Gemma 4 12B QAT",
        "gemma4-26b-a4b" => "Gemma 4 26B-A4B QAT",
        "deepseek-r1-8b" => "DeepSeek-R1-8B",
        "phi4-mini" => "Phi-4-mini",
        "qwen38-27b-q3" => "Qwen3.8-27B Q3",
        "ornith-35b-a3b-q3" => "Ornith 1.5 35B-A3B Q3",
        "ornith-35b-a3b-q2" => "Ornith 1.5 35B-A3B Q2",
        "ornith-35b-a3b-q4" => "Ornith 1.5 35B-A3B Q4",
        "qwen4-35b-a3b-131k" => "Qwen4-35B-A3B IQ1_S",
        "qwen4-35b-a3b-q4-xl" => "Qwen4-35B-A3B Q4_K_XL",
        "qwen4-35b-a3b-q2-xl" => "Qwen4-35B-A3B Q2_K_XL",
        "qwen4-35b-a3b-iq2-xxs" => "Qwen4-35B-A3B IQ2_XXS",
        "qwen4-35b-a3b-iq2-xxs-loop" => "Qwen4-35B-A3B IQ2_XXS · loop3",
        "qwen4-35b-a3b-iq1s-loop" => "Qwen4-35B-A3B IQ1_S · loop3",
        "qwen4-35b-a3b-iq2-xxs-loop-vision" => "Qwen4-35B-A3B IQ2_XXS · loop3 Vision",
        "qwen4-35b-a3b-iq1s-loop-vision" => "Qwen4-35B-A3B IQ1_S · loop3 Vision",
        "qwen4-35b-a3b-q4" => "Qwen4-35B-A3B Q4",
        "qwen4-35b-a3b-q3" => "Qwen4-35B-A3B Q3",
        "bonsai-25-27b-q2" => "Bonsai 2.5 27B Q2_0",
        "bonsai-25-27b-ptq" => "Bonsai 2.5 27B PTQ1_0",
        _ => name,
    };

    private static string Truncate(string s, int n) => s.Length <= n ? s : s[..n] + "…";

    // ---------- lifecycle ----------
    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        try
        {
            var hwnd = new WindowInteropHelper(this).Handle;
            int on = 1;
            DwmSetWindowAttribute(hwnd, 20, ref on, sizeof(int));
            DwmSetWindowAttribute(hwnd, 19, ref on, sizeof(int));
        }
        catch { /* older Windows */ }
    }

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

    private async void OnLoaded(object sender, RoutedEventArgs e)
    {
        SidecarText.Text = $"API: starting :{Sidecar.GuiPort} / llama :{Sidecar.LlamaPort}…";
        _sidecarReady = await _sidecar.EnsureAsync();
        if (!_sidecarReady)
        {
            SidecarText.Text = $"API: failed to start on :{Sidecar.GuiPort}";
            SidebarNotice.Text = $"Could not start the Python sidecar (port {Sidecar.GuiPort}). Check that the port is free and .venv is ready.";
            return;
        }
        SidecarText.Text = $"API :{Sidecar.GuiPort} · connecting…";
        await LoadProfilesAsync();
        await RefreshStatusAsync();
        await LoadBenchmarksAsync();
        _statusTimer.Start();
        AppendWelcome();
        InputBox.Focus();
    }

    private void OnClosing(object? sender, System.ComponentModel.CancelEventArgs e)
    {
        _statusTimer.Stop();
        _agentTimer.Stop();
        try
        {
            if (_serverManaged)
                Task.Run(async () => await _api.PostAsync("/api/server/stop", new { })).Wait(3000);
        }
        catch { /* sidecar may already be gone */ }
        _sidecar.Stop();
    }

    private async void OnWindowKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.L && (Keyboard.Modifiers & ModifierKeys.Control) != 0)
        {
            InputBox.Focus();
            e.Handled = true;
        }
    }

    // ---------- profiles / models ----------
    private async Task LoadProfilesAsync()
    {
        try
        {
            var d = await _api.GetAsync("/api/profiles");
            _profiles.Clear();
            if (d.TryGetProperty("profiles", out var arr) && arr.ValueKind == JsonValueKind.Array)
            {
                foreach (var p in arr.EnumerateArray())
                {
                    _profiles.Add(new ProfileDto
                    {
                        Name = JStr(p, "name"),
                        Model = JStr(p, "model"),
                        Quant = JStr(p, "quant"),
                        License = JStr(p, "license"),
                        Note = JStr(p, "note"),
                        Available = JBool(p, "available"),
                        Downloadable = JBool(p, "downloadable"),
                        Vision = JBool(p, "vision"),
                        Ctx = JInt(p, "ctx"),
                        SizeGb = JDouble(p, "size_gb"),
                        MissingGb = JDouble(p, "missing_gb"),
                        Repo = JStr(p, "repo"),
                    });
                }
            }
            string keepSelected = _selected?.Name ?? "";
            _selected = _profiles.FirstOrDefault(p => p.Name == keepSelected)
                        ?? _profiles.FirstOrDefault(p => p.Name == "qwen35-4b" && p.Available)
                        ?? _profiles.FirstOrDefault(p => p.Available)
                        ?? _profiles.FirstOrDefault();
            RebuildModelList();
            SelectProfile(_selected);
        }
        catch (Exception ex)
        {
            SidebarNotice.Text = "Profiles: " + ex.Message;
        }
    }

    private void RebuildModelList()
    {
        string filter = ModelSearch.Text.Trim();
        if (filter == "Search models") filter = "";
        string keep = _selected?.Name ?? "";
        _suppressSelection = true;
        _modelItems.Clear();
        foreach (var p in _profiles)
        {
            string hay = (p.Name + " " + PrettyName(p.Name) + " " + p.Quant).ToLowerInvariant();
            if (filter.Length > 0 && !hay.Contains(filter.ToLowerInvariant())) continue;
            bool loaded = _loadedProfile == p.Name && (_serverRunning || _serverStarting);
            bool starting = _loadedProfile == p.Name && _serverStarting;
            var vm = new ProfileVm
            {
                Name = p.Name,
                Title = PrettyName(p.Name),
                Sub = $"{p.Quant} · {p.Ctx:N0} ctx · {p.SizeGb:0.00} GB",
                Badge = !p.Available ? "missing" : starting ? "loading" : loaded ? "loaded" : "local",
                DotBrush = !p.Available ? DimBrush : starting ? YellowBrush : loaded ? GreenBrush : AccentBrush,
                TitleBrush = p.Available ? TextBrush : MutedBrush,
                BadgeBg = !p.Available ? Br("#35252B") : starting ? Br("#3B3018") : loaded ? Br("#1F3A2B") : Br("#252A38"),
                BadgeFg = !p.Available ? Br("#9C7C86") : starting ? YellowBrush : loaded ? GreenBrush : MutedBrush,
            };
            _modelItems.Add(vm);
        }
        _suppressSelection = false;
        var match = _modelItems.FirstOrDefault(m => m.Name == keep) ?? _modelItems.FirstOrDefault();
        if (match != null) ModelList.SelectedItem = match;
    }

    private void SelectProfile(ProfileDto? p)
    {
        _selected = p;
        UpdateContextOptions();
        UpdateModelDetails();
    }

    private void ModelList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressSelection) return;
        if (ModelList.SelectedItem is ProfileVm vm)
        {
            _selected = _profiles.FirstOrDefault(p => p.Name == vm.Name);
            UpdateContextOptions();
            UpdateModelDetails();
        }
    }

    private void UpdateContextOptions()
    {
        if (ContextBox == null) return;
        ContextBox.Items.Clear();
        if (_selected == null) return;
        var presets = new[] { 8192, 32768, 65536, 98304, 131072, 163840, 196608, 262144 }
            .Where(n => n <= _selected.Ctx).ToList();
        if (!presets.Contains(_selected.Ctx)) presets.Add(_selected.Ctx);
        CtxOption? preferred = null;
        foreach (var n in presets.Distinct().OrderBy(x => x))
        {
            var o = new CtxOption { Value = n, Text = $"{n:N0} tokens" };
            ContextBox.Items.Add(o);
            if (n == _selected.Ctx) preferred = o;
        }
        ContextBox.SelectedItem = preferred ?? ContextBox.Items.Cast<CtxOption>().LastOrDefault();
        UpdateContextInfo();
    }

    private void ContextBox_SelectionChanged(object sender, SelectionChangedEventArgs e) => UpdateContextInfo();

    private void UpdateContextInfo()
    {
        if (ContextInfo == null) return;
        int ctx = (ContextBox?.SelectedItem as CtxOption)?.Value ?? 0;
        string usage = _lastPromptTokens > 0 ? $"Last prompt: {_lastPromptTokens:N0} tokens" : "No messages yet";
        ContextInfo.Text = ctx > 0 ? $"{usage}\nContext window: {ctx:N0} tokens" : "—";
    }

    private void UpdateModelDetails()
    {
        if (ModelDetails == null) return;
        if (_selected == null)
        {
            ModelDetails.Text = "—";
            UpdateActionButton();
            UpdateImageUi();
            return;
        }
        var p = _selected;
        string visionText = p.Vision ? "Vision: 対応（画像添付可）" : "Vision: 未対応";
        ModelDetails.Text = $"{PrettyName(p.Name)}\n{p.Model}\n\n{p.Quant} · {p.SizeGb:0.00} GB\n{visionText}\nLicense: {p.License}\n\n{p.Note}";
        if (!_serverRunning && !_serverStarting && !_serverManaged)
        {
            TopModelTitle.Text = PrettyName(p.Name);
            TopModelSub.Text = $"{p.Quant} · {p.Ctx:N0} context · {p.SizeGb:0.00} GB";
            TopCtxText.Text = $"{p.Ctx:N0} ctx";
        }
        UpdateActionButton();
        UpdateImageUi();
    }

    private void UpdateActionButton()
    {
        if (ModelActionButton == null) return;
        bool downloading = _downloadStatus == "downloading";
        if (downloading)
        {
            DownloadPanel.Visibility = Visibility.Visible;
            DownloadText.Text = $"{PrettyName(_downloadProfile)} · {_downloadPct:0}% · {_downloadBytes / 1e9:0.0}/{_downloadTotal / 1e9:0.0} GB";
            DownloadBar.Value = Math.Clamp(_downloadPct, 0, 100);
            ModelActionButton.Content = "Downloading…";
            ModelActionButton.IsEnabled = false;
            return;
        }
        DownloadPanel.Visibility = Visibility.Collapsed;
        if (_selected == null)
        {
            ModelActionButton.Content = "Download";
            ModelActionButton.IsEnabled = false;
            return;
        }
        if (_selected.Available)
        {
            bool loaded = _loadedProfile == _selected.Name && (_serverRunning || _serverStarting);
            ModelActionButton.Content = loaded ? "Delete (eject first)" : "Delete local file";
            ModelActionButton.IsEnabled = !_busy && !loaded;
        }
        else if (_selected.Downloadable)
        {
            ModelActionButton.Content = _selected.MissingGb > 0 ? $"Download ({_selected.MissingGb:0.0} GB)" : "Download";
            ModelActionButton.IsEnabled = !_busy;
        }
        else
        {
            ModelActionButton.Content = "No download source";
            ModelActionButton.IsEnabled = false;
        }
    }

    private void UpdateImageUi()
    {
        if (AttachImageButton != null)
            AttachImageButton.IsEnabled = !_busy && _selected?.Vision == true;
        if (_selected == null || !_selected.Vision)
            ClearAttachedImage();
    }

    private void ClearAttachedImage()
    {
        _attachedImageDataUrl = null;
        _attachedImageName = "";
        if (AttachmentBar != null) AttachmentBar.Visibility = Visibility.Collapsed;
        if (ImageNameText != null) ImageNameText.Text = "";
    }

    private void ClearImage_Click(object sender, RoutedEventArgs e) => ClearAttachedImage();

    private void AttachImage_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null || !_selected.Vision)
        {
            SidebarNotice.Text = "画像入力は Qwen4 ビジョン対応モデルでのみ利用できます。";
            return;
        }
        var dlg = new OpenFileDialog
        {
            Title = "画像を選択",
            Filter = "Images|*.png;*.jpg;*.jpeg;*.webp;*.gif;*.bmp|All files|*.*",
        };
        if (dlg.ShowDialog(this) != true) return;
        try
        {
            var fi = new FileInfo(dlg.FileName);
            if (fi.Length > 32 * 1024 * 1024)
            {
                SidebarNotice.Text = "画像が大きすぎます（最大32MB）。";
                return;
            }
            string ext = fi.Extension.ToLowerInvariant();
            string mime = ext switch
            {
                ".png" => "image/png",
                ".webp" => "image/webp",
                ".gif" => "image/gif",
                ".bmp" => "image/bmp",
                _ => "image/jpeg",
            };
            _attachedImageDataUrl = $"data:{mime};base64,{Convert.ToBase64String(File.ReadAllBytes(dlg.FileName))}";
            _attachedImageName = fi.Name;
            ImageNameText.Text = $"画像: {fi.Name} ({fi.Length / 1024.0:0} KB)";
            AttachmentBar.Visibility = Visibility.Visible;
            SidebarNotice.Text = "画像を添付しました。メッセージと一緒に送信してください。";
        }
        catch (Exception ex)
        {
            SidebarNotice.Text = "画像読み込み失敗: " + ex.Message;
        }
    }

    private void SetDownloadFields(JsonElement dl)
    {
        _downloadId = JStr(dl, "id");
        _downloadProfile = JStr(dl, "profile");
        _downloadStatus = JStr(dl, "status");
        _downloadPct = JDouble(dl, "pct");
        _downloadBytes = JDouble(dl, "bytes");
        _downloadTotal = JDouble(dl, "total_bytes");
        _downloadCurrent = JStr(dl, "current_file");
        _downloadError = JStr(dl, "error");
    }

    private async void ModelAction_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null || _busy) return;
        if (_selected.Available)
        {
            bool loaded = _loadedProfile == _selected.Name && (_serverRunning || _serverStarting);
            if (loaded)
            {
                SidebarNotice.Text = "Eject the model before deleting it.";
                return;
            }
            var confirm = MessageBox.Show(
                this,
                $"Delete {PrettyName(_selected.Name)} ({_selected.SizeGb:0.00} GB)?\n\n{_selected.Model}",
                "Delete model file",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning);
            if (confirm != MessageBoxResult.Yes) return;
            try
            {
                var d = await _api.PostAsync("/api/models/delete", new { profile = _selected.Name });
                SidebarNotice.Text = $"Deleted {PrettyName(_selected.Name)} · freed {JDouble(d, "freed_gb"):0.00} GB";
                await LoadProfilesAsync();
            }
            catch (Exception ex)
            {
                SidebarNotice.Text = "Delete failed: " + ex.Message;
            }
        }
        else if (_selected.Downloadable)
        {
            try
            {
                var d = await _api.PostAsync("/api/models/download", new { profile = _selected.Name });
                if (d.TryGetProperty("download", out var dl)) SetDownloadFields(dl);
                SidebarNotice.Text = $"Downloading {PrettyName(_selected.Name)}…";
                UpdateActionButton();
            }
            catch (Exception ex)
            {
                SidebarNotice.Text = "Download failed: " + ex.Message;
            }
        }
    }

    private async void RefreshModels_Click(object sender, RoutedEventArgs e)
    {
        await LoadProfilesAsync();
        await RefreshStatusAsync();
    }

    private void ModelSearch_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (ModelSearchHint != null)
            ModelSearchHint.Visibility = string.IsNullOrEmpty(ModelSearch.Text) ? Visibility.Visible : Visibility.Collapsed;
        if (_profiles.Count > 0) RebuildModelList();
    }

    // ---------- server ----------
    private void SetBusy(bool busy)
    {
        _busy = busy;
        LoadButton.IsEnabled = !busy && !_serverRunning && !_serverStarting && _selected?.Available == true;
        SendButton.IsEnabled = !busy;
        UpdateActionButton();
        UpdateImageUi();
    }

    private async void LoadModel_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null || !_selected.Available || _busy) return;
        int ctx = (ContextBox.SelectedItem as CtxOption)?.Value ?? _selected.Ctx;
        SetBusy(true);
        SidebarNotice.Text = $"Loading {PrettyName(_selected.Name)} at {ctx:N0} ctx…";
        try
        {
            await _api.PostAsync("/api/server/start", new { profile = _selected.Name, ctx });
            bool ok = await WaitForServerAsync(120);
            if (!ok) SidebarNotice.Text = "Server did not become ready. Check the log.";
        }
        catch (Exception ex)
        {
            SidebarNotice.Text = "Load failed: " + ex.Message;
        }
        finally
        {
            SetBusy(false);
            await RefreshStatusAsync();
        }
    }

    private async Task<bool> WaitForServerAsync(int seconds)
    {
        for (int i = 0; i < seconds; i++)
        {
            await Task.Delay(1000);
            try
            {
                var st = await _api.GetAsync("/api/status");
                var s = st.GetProperty("server");
                if (JBool(s, "running")) return true;
                string err = JStr(s, "error");
                if (err.Length > 0) { SidebarNotice.Text = "Error: " + err; return false; }
            }
            catch { /* sidecar busy */ }
        }
        return false;
    }

    private async void Eject_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            await _api.PostAsync("/api/server/stop", new { });
            SidebarNotice.Text = "Model ejected.";
        }
        catch (Exception ex) { SidebarNotice.Text = ex.Message; }
        await RefreshStatusAsync();
    }

    private async Task RefreshStatusAsync()
    {
        if (!_sidecarReady || _refreshing) return;
        _refreshing = true;
        try
        {
            var d = await _api.GetAsync("/api/status");
            var s = d.GetProperty("server");
            var sys = d.GetProperty("system");
            int openaiPort = JInt(d, "openai_port");
            string openaiUrl = JStr(d, "openai_url");
            bool openaiRunning = JBool(d, "openai_running");
            string openaiError = JStr(d, "openai_error");
            if (openaiPort > 0)
            {
                _openaiPort = openaiPort;
                if (OpenAiUrlText != null)
                    OpenAiUrlText.Text = openaiUrl.Length > 0 ? openaiUrl : $"http://127.0.0.1:{openaiPort}/v1";
                if (!_apiPortInitialized && ApiPortBox != null)
                {
                    ApiPortBox.Text = openaiPort.ToString();
                    _apiPortInitialized = true;
                }
                SidecarText.Text = $"API :{Sidecar.GuiPort} · OpenAI :{openaiPort}";
            }
            bool downloadDone = false, downloadFailed = false;
            string downloadMsg = "";
            if (d.TryGetProperty("download", out var dl) && dl.ValueKind == JsonValueKind.Object)
            {
                SetDownloadFields(dl);
                if (_downloadStatus == "done" && _downloadId.Length > 0 && _downloadId != _notifiedDownloadId)
                {
                    _notifiedDownloadId = _downloadId;
                    downloadDone = true;
                    downloadMsg = $"Downloaded: {PrettyName(_downloadProfile)}";
                }
                else if (_downloadStatus == "error" && _downloadId.Length > 0 && _downloadId != _notifiedDownloadId)
                {
                    _notifiedDownloadId = _downloadId;
                    downloadFailed = true;
                    downloadMsg = "Download failed: " + _downloadError;
                }
            }
            else
            {
                _downloadStatus = "";
            }
            bool running = JBool(s, "running");
            bool managed = JBool(s, "managed");
            bool starting = JBool(s, "starting");
            string prof = JStr(s, "profile");
            int ctx = JInt(s, "ctx");
            string err = JStr(s, "error");
            bool changed = (_loadedProfile != prof) || (_serverStarting != starting) || (_serverRunning != running);
            _serverRunning = running;
            _serverManaged = managed;
            _serverStarting = starting;
            _loadedProfile = prof.Length > 0 ? prof : _loadedProfile;

            if (running)
            {
                TopStatusText.Text = managed ? "Loaded" : "External server";
                TopStatusDot.Fill = GreenBrush;
                TopStatusPill.Background = Br("#1E3327");
                var p = _profiles.FirstOrDefault(x => x.Name == prof);
                TopModelTitle.Text = p != null ? PrettyName(p.Name) : prof;
                TopModelSub.Text = $"{p?.Quant ?? "local"} · {(ctx > 0 ? ctx : p?.Ctx ?? 0):N0} context";
                TopCtxText.Text = $"{(ctx > 0 ? ctx : p?.Ctx ?? 0):N0} ctx";
            }
            else if (starting)
            {
                TopStatusText.Text = "Loading…";
                TopStatusDot.Fill = YellowBrush;
                TopStatusPill.Background = Br("#3A2F17");
                TopModelTitle.Text = PrettyName(prof);
                TopModelSub.Text = "Loading model into VRAM…";
            }
            else
            {
                TopStatusText.Text = "Not loaded";
                TopStatusDot.Fill = MutedBrush;
                TopStatusPill.Background = Br("#22262F");
                _loadedProfile = "";
                if (_selected != null)
                {
                    TopModelTitle.Text = PrettyName(_selected.Name);
                    TopModelSub.Text = $"{_selected.Quant} · {_selected.Ctx:N0} context · {_selected.SizeGb:0.00} GB";
                    TopCtxText.Text = $"{_selected.Ctx:N0} ctx";
                }
                else
                {
                    TopModelTitle.Text = "No model loaded";
                    TopModelSub.Text = "Select a local model from the left sidebar";
                }
            }

            if (starting) SidebarNotice.Text = $"Loading {PrettyName(prof)}…";
            else if (err.Length > 0) SidebarNotice.Text = "Error: " + err;
            else if (running) SidebarNotice.Text = $"Loaded: {PrettyName(prof)} · {(ctx > 0 ? ctx : 0):N0} ctx";
            else if (_selected != null && !_selected.Available) SidebarNotice.Text = "Model file is missing.";
            else if (_selected != null) SidebarNotice.Text = "Ready. Press Load Model.";

            if (downloadDone) { SidebarNotice.Text = downloadMsg; await LoadProfilesAsync(); }
            else if (downloadFailed) { SidebarNotice.Text = downloadMsg; }

            if (ApiStatusText != null && _openaiPort > 0)
            {
                if (!openaiRunning)
                    ApiStatusText.Text = "Port unavailable: " + (openaiError.Length > 0 ? openaiError : "gateway is not listening");
                else if (running)
                    ApiStatusText.Text = $"Listening on :{_openaiPort} · model loaded ({PrettyName(prof)})";
                else
                    ApiStatusText.Text = $"Listening on :{_openaiPort} · no model loaded (chat returns 502)";
            }

            LoadButton.IsEnabled = !_busy && !running && !starting && _selected?.Available == true;
            EjectButton.IsEnabled = managed && (running || starting);
            UpdateActionButton();

            double ramTotal = JDouble(sys, "ram_total_gb");
            double ramUsed = JDouble(sys, "ram_used_gb");
            double ramPct = JDouble(sys, "ram_pct");
            RamText.Text = ramTotal > 0 ? $"{ramUsed:0.0} / {ramTotal:0.0} GB" : "—";
            RamBar.Value = Math.Clamp(ramPct, 0, 100);
            double rss = JDouble(sys, "server_rss_mb");
            RssText.Text = rss > 0 ? $"RSS {rss:0} MB" : "RSS —";
            if (sys.TryGetProperty("gpu", out var gpus) && gpus.ValueKind == JsonValueKind.Array && gpus.GetArrayLength() > 0)
            {
                var g = gpus[0];
                double used = JDouble(g, "used_mib"), total = JDouble(g, "total_mib");
                VramText.Text = $"{used / 1024:0.00} / {total / 1024:0.00} GB";
                VramBar.Maximum = Math.Max(1, total);
                VramBar.Value = used;
                GpuText.Text = $"GPU {JDouble(g, "util_pct"):0}% · {JDouble(g, "temp_c"):0}°C";
            }
            else
            {
                VramText.Text = "—";
                GpuText.Text = "GPU —";
            }

            if (changed) RebuildModelList();
            UpdateContextInfo();
        }
        catch (Exception ex)
        {
            SidecarText.Text = "API: error · " + ex.Message;
        }
        finally { _refreshing = false; }
    }

    // ---------- navigation / settings ----------
    private void Nav_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button b && b.Tag is string tag) ShowView(tag);
    }

    private void ShowView(string tag)
    {
        ChatView.Visibility = tag == "chat" ? Visibility.Visible : Visibility.Collapsed;
        AgentView.Visibility = tag == "agent" ? Visibility.Visible : Visibility.Collapsed;
        BenchView.Visibility = tag == "bench" ? Visibility.Visible : Visibility.Collapsed;
        var activeBg = Br("#2B2C48");
        var activeFg = Br("#CFC4FF");
        foreach (var b in new[] { NavChat, NavAgent, NavBench })
        {
            bool on = (b.Tag as string) == tag;
            b.Background = on ? activeBg : Brushes.Transparent;
            b.Foreground = on ? activeFg : MutedBrush;
        }
        if (tag == "bench") _ = LoadBenchmarksAsync();
    }

    private void ToggleSettings_Click(object sender, RoutedEventArgs e)
    {
        bool visible = SettingsPanel.Visibility == Visibility.Visible;
        SettingsPanel.Visibility = visible ? Visibility.Collapsed : Visibility.Visible;
        SettingsColumn.Width = new GridLength(visible ? 0 : 300);
    }

    private async void ApplyApiPort_Click(object sender, RoutedEventArgs e)
    {
        if (!int.TryParse(ApiPortBox.Text.Trim(), out int port) || port < 1 || port > 65535)
        {
            SidebarNotice.Text = "Port must be an integer 1..65535.";
            return;
        }
        ApplyApiPortButton.IsEnabled = false;
        try
        {
            var d = await _api.PostAsync("/api/settings/openai_port", new { port });
            int actual = JInt(d, "openai_port", port);
            _openaiPort = actual;
            _apiPortInitialized = true;
            ApiPortBox.Text = actual.ToString();
            string url = JStr(d, "openai_url", $"http://127.0.0.1:{actual}/v1");
            OpenAiUrlText.Text = url;
            SidebarNotice.Text = $"OpenAI API port set to {actual} ({url})";
            await RefreshStatusAsync();
        }
        catch (Exception ex)
        {
            SidebarNotice.Text = "Port change failed: " + ex.Message;
        }
        finally
        {
            ApplyApiPortButton.IsEnabled = true;
        }
    }

    private void TempSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (TempValue != null) TempValue.Text = TempSlider.Value.ToString("0.00");
    }

    private void TopPSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (TopPValue != null) TopPValue.Text = TopPSlider.Value.ToString("0.00");
    }

    // ---------- chat ----------
    private void AppendWelcome()
    {
        if (!ChatBox.Document.Blocks.Any())
        {
            AppendAssistant("こんにちは。**HIKARI-K** です。左のサイドバーでモデルを選んで **Load Model** を押し、チャットを始めてください。\n\n8GB VRAM で 262k（Qwen3.5-4B）または 163k（Ornith 9B）の長文コンテキストを扱えます。", "");
        }
    }

    private void AppendChat(string role, string content, string meta = "")
    {
        bool user = role == "user";
        var p = new Paragraph
        {
            Margin = user ? new Thickness(90, 5, 0, 5) : new Thickness(0, 5, 70, 5),
            Background = user ? Br("#242A45") : Br("#1B1F29"),
            TextAlignment = user ? TextAlignment.Right : TextAlignment.Left,
            FontSize = 13,
        };
        p.Inlines.Add(new Run(user ? "You   " : "HIKARI-K   ")
        {
            FontWeight = FontWeights.Bold,
            FontSize = 10.5,
            Foreground = user ? Br("#9FB6DA") : AccentBrush,
        });
        if (user)
        {
            p.Inlines.Add(new Run(content) { Foreground = TextBrush });
            ChatBox.Document.Blocks.Add(p);
        }
        else
        {
            AppendAssistant(content, meta, p);
            return;
        }
        if (meta.Length > 0) ChatBox.Document.Blocks.Add(new Paragraph(new Run(meta)) { FontSize = 10, Foreground = MutedBrush, Margin = new Thickness(0, 0, 70, 8), TextAlignment = TextAlignment.Left });
        ChatBox.ScrollToEnd();
    }

    private void AppendAssistant(string content, string meta, Paragraph? first = null)
    {
        var parts = content.Split("```");
        Paragraph? current = first;
        for (int i = 0; i < parts.Length; i++)
        {
            if (i % 2 == 1)
            {
                string code = parts[i];
                int nl = code.IndexOf('\n');
                if (nl >= 0 && nl < 24) code = code[(nl + 1)..];
                var cp = new Paragraph(new Run(code.TrimEnd()))
                {
                    FontFamily = new FontFamily("Consolas"),
                    FontSize = 12,
                    Background = Br("#0B0E14"),
                    Foreground = Br("#D7E2F0"),
                    Margin = new Thickness(4, 3, 70, 5),
                };
                ChatBox.Document.Blocks.Add(cp);
                current = null;
            }
            else if (parts[i].Trim().Length > 0)
            {
                if (current != null) { current.Inlines.Add(new Run(parts[i])); ChatBox.Document.Blocks.Add(current); current = null; }
                else
                {
                    var np = new Paragraph(new Run(parts[i])) { FontSize = 13, Foreground = TextBrush, Margin = new Thickness(0, 5, 70, 5) };
                    ChatBox.Document.Blocks.Add(np);
                }
            }
        }
        if (meta.Length > 0)
            ChatBox.Document.Blocks.Add(new Paragraph(new Run(meta)) { FontSize = 10, Foreground = MutedBrush, Margin = new Thickness(0, 0, 70, 8) });
        ChatBox.ScrollToEnd();
    }

    private void ClearChat_Click(object sender, RoutedEventArgs e)
    {
        _history.Clear();
        _lastPromptTokens = 0;
        ClearAttachedImage();
        ChatBox.Document.Blocks.Clear();
        ChatMeta.Text = "Ready";
        UpdateContextInfo();
        AppendWelcome();
    }

    private async void Send_Click(object sender, RoutedEventArgs e) => await SendAsync();

    private void InputBox_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0)
        {
            e.Handled = true;
            _ = SendAsync();
        }
    }

    private async Task SendAsync()
    {
        if (_busy) return;
        string text = InputBox.Text.Trim();
        bool hasImage = !string.IsNullOrEmpty(_attachedImageDataUrl);
        if (text.Length == 0 && !hasImage) return;
        if (!_serverRunning)
        {
            SidebarNotice.Text = "Load a model before sending a message.";
            return;
        }
        if (hasImage && (_selected == null || !_selected.Vision))
        {
            SidebarNotice.Text = "画像入力は Qwen4 ビジョン対応モデルでのみ利用できます。";
            return;
        }
        if (text.Length == 0) text = "この画像について説明してください。";
        string? dataUrl = _attachedImageDataUrl;
        string imageName = _attachedImageName;
        object userContent = text;
        string displayText = text;
        if (hasImage && dataUrl != null)
        {
            userContent = new object[]
            {
                new { type = "text", text },
                new { type = "image_url", image_url = new { url = dataUrl } },
            };
            displayText = text + $"\n[画像: {imageName}]";
        }
        _busy = true;
        SendButton.IsEnabled = false;
        InputBox.IsEnabled = false;
        UpdateImageUi();
        _history.Add(("user", userContent));
        AppendChat("user", displayText);
        InputBox.Text = "";
        ClearAttachedImage();
        ChatMeta.Text = "Generating…";
        try
        {
            var messages = new List<object>();
            string sys = SystemPromptBox.Text.Trim();
            if (sys.Length > 0) messages.Add(new { role = "system", content = sys });
            foreach (var (r, c) in _history) messages.Add(new { role = r, content = c });
            var d = await _api.PostAsync("/api/chat", new
            {
                messages,
                max_tokens = ParseInt(MaxTokensBox.Text, 1024, 1, 8192),
                temperature = TempSlider.Value,
                top_p = TopPSlider.Value,
                enable_thinking = false,
            });
            string content = JStr(d, "content");
            if (content.Length == 0) content = JStr(d, "reasoning");
            int pt = JInt(d, "prompt_tokens"), ct = JInt(d, "completion_tokens");
            double tps = JDouble(d, "tokens_per_s"), el = JDouble(d, "elapsed_s");
            _lastPromptTokens = pt;
            _history.Add(("assistant", content));
            AppendChat("assistant", content, $"{pt} prompt + {ct} completion · {tps:0.0} tok/s · {el:0.0}s");
            ChatMeta.Text = $"{ct} tokens · {tps:0.0} tok/s · {el:0.0}s";
            UpdateContextInfo();
        }
        catch (Exception ex)
        {
            AppendChat("assistant", "エラー: " + ex.Message);
            SidebarNotice.Text = ex.Message;
            ChatMeta.Text = "Error";
        }
        finally
        {
            _busy = false;
            SendButton.IsEnabled = true;
            InputBox.IsEnabled = true;
            UpdateImageUi();
            InputBox.Focus();
        }
    }

    // ---------- agent ----------
    private async void RunAgent_Click(object sender, RoutedEventArgs e)
    {
        if (!_serverRunning) { AgentStatus.Text = "Load a model first."; return; }
        string task = AgentTask.Text.Trim();
        if (task.Length == 0) { AgentStatus.Text = "Task is empty."; return; }
        try
        {
            var d = await _api.PostAsync("/api/agent/start", new
            {
                task,
                workspace = AgentWorkspace.Text.Trim(),
                max_steps = ParseInt(AgentMaxSteps.Text, 20, 1, 40),
            });
            _agentId = JStr(d, "id");
            _stepItems.Clear();
            AgentSummary.Text = "Running…";
            AgentStatus.Text = "Running…";
            AgentRunButton.IsEnabled = false;
            _lastAgentStatus = "running";
            _agentTimer.Start();
        }
        catch (Exception ex) { AgentStatus.Text = ex.Message; }
    }

    private async Task PollAgentAsync()
    {
        if (_agentId == null) return;
        try
        {
            var d = await _api.GetAsync($"/api/agent/{_agentId}");
            if (!d.TryGetProperty("run", out var run)) return;
            string status = JStr(run, "status");
            if (run.TryGetProperty("steps", out var steps) && steps.ValueKind == JsonValueKind.Array)
            {
                _stepItems.Clear();
                foreach (var s in steps.EnumerateArray())
                {
                    string args = "{}";
                    if (s.TryGetProperty("args", out var a)) args = a.GetRawText();
                    _stepItems.Add(new StepVm
                    {
                        Header = $"[{JInt(s, "index")}] {JStr(s, "tool")}",
                        Args = Truncate(args.Replace("\r", "").Replace("\n", " "), 220),
                        Obs = Truncate(JStr(s, "observation"), 1500),
                    });
                }
            }
            if (status != _lastAgentStatus)
            {
                _lastAgentStatus = status;
                if (status == "running") { AgentStatus.Text = "Running…"; AgentSummary.Text = "Running…"; }
                else
                {
                    _agentTimer.Stop();
                    AgentRunButton.IsEnabled = true;
                    bool success = JBool(run, "success");
                    string summary = JStr(run, "summary"), err = JStr(run, "error");
                    AgentStatus.Text = status == "done" ? (success ? "完了（テスト通過）" : "終了（未完了）") : "エラー: " + err;
                    AgentSummary.Text = status == "done" ? (summary.Length > 0 ? summary : (success ? "Completed." : "Stopped: " + err)) : "Error: " + err;
                }
            }
        }
        catch (Exception ex)
        {
            _agentTimer.Stop();
            AgentRunButton.IsEnabled = true;
            AgentStatus.Text = ex.Message;
        }
    }

    // ---------- benchmarks ----------
    private async void RefreshBench_Click(object sender, RoutedEventArgs e) => await LoadBenchmarksAsync();

    private async Task LoadBenchmarksAsync()
    {
        try
        {
            var d = await _api.GetAsync("/api/benchmarks");
            BenchPanel.Children.Clear();
            if (!d.TryGetProperty("cards", out var cards) || cards.ValueKind != JsonValueKind.Array) return;
            foreach (var c in cards.EnumerateArray())
            {
                var sp = new StackPanel();
                sp.Children.Add(new TextBlock { Text = JStr(c, "title"), FontSize = 11, Foreground = MutedBrush });
                sp.Children.Add(new TextBlock { Text = JStr(c, "value"), FontSize = 24, FontWeight = FontWeights.Bold, Foreground = TextBrush, Margin = new Thickness(0, 7, 0, 4) });
                sp.Children.Add(new TextBlock { Text = JStr(c, "detail"), FontSize = 10.5, Foreground = MutedBrush, TextWrapping = TextWrapping.Wrap });
                var card = new Border
                {
                    Width = 236, Margin = new Thickness(6), Padding = new Thickness(15), CornerRadius = new CornerRadius(12),
                    Background = Br("#1B1E26"), BorderBrush = Br("#2A2F3B"), BorderThickness = new Thickness(1), Child = sp,
                };
                BenchPanel.Children.Add(card);
            }
        }
        catch (Exception ex)
        {
            BenchPanel.Children.Clear();
            BenchPanel.Children.Add(new TextBlock { Text = "Benchmarks: " + ex.Message, Foreground = MutedBrush, Margin = new Thickness(8) });
        }
    }
}
