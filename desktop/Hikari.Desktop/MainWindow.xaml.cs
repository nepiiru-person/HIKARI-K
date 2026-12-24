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

public sealed class VariantOption
{
    public string Quant { get; set; } = "";
    public string Profile { get; set; } = "";
    public string Hint { get; set; } = "";
    public string License { get; set; } = "";
    public string Repo { get; set; } = "";
    public string Note { get; set; } = "";
    public bool Available { get; set; }
    public bool Downloadable { get; set; }
    public double SizeGb { get; set; }
    public double MissingGb { get; set; }
    public int DefaultLoop { get; set; } = 3;
    public override string ToString()
    {
        string avail = Available ? "ローカル" : "未導入";
        return $"{Quant}  ·  {Hint}  ({avail})";
    }
}

public sealed class LoopOption
{
    public int Value { get; set; }
    public string Label { get; set; } = "";
    public string Hint { get; set; } = "";
    public override string ToString() => Label;
}

public partial class MainWindow : Window
{
    private sealed class ProfileDto
    {
        public string Name = "", Model = "", Quant = "", License = "", Note = "", Repo = "";
        public bool Available, Downloadable, Vision;
        public int Ctx;
        public double SizeGb, MissingGb;
        public string Configurable = "";
        public List<VariantOption> Variants = new();
        public List<LoopOption> Loops = new();
        public string DefaultVariant = "";
        public int DefaultLoop = 3;
        public bool DefaultVision;
        public int MaxCtx;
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
    private bool _qwen4Ready, _qwen4Suppress, _qwen4Initialized;
    private string _qwen4Quant = "";
    private int _qwen4Loop = 3;
    private bool _qwen4Vision;
    private string _loadedQuant = "";
    private int _loadedLoop;
    private bool _loadedVision;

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
        _qwen4Ready = true;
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
        "qwen4-35b-a3b" => "Qwen4 35B-A3B",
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
        "qwen4-35b-a3b-iq1s-loop" => "Qwen4-35B-A3B IQ1_S · loop2",
        "qwen4-35b-a3b-iq2-xxs-loop-vision" => "Qwen4-35B-A3B IQ2_XXS · loop3 Vision",
        "qwen4-35b-a3b-iq1s-loop-vision" => "Qwen4-35B-A3B IQ1_S · loop2 Vision",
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
                        Configurable = JStr(p, "configurable"),
                        DefaultVariant = JStr(p, "default_variant"),
                        DefaultLoop = JInt(p, "default_loop", 3),
                        DefaultVision = JBool(p, "default_vision"),
                        MaxCtx = JInt(p, "max_ctx", JInt(p, "ctx")),
                    });
                    var dto = _profiles[^1];
                    if (p.TryGetProperty("loops", out var loops) && loops.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var l in loops.EnumerateArray())
                        {
                            dto.Loops.Add(new LoopOption
                            {
                                Value = JInt(l, "value"),
                                Label = JStr(l, "label"),
                                Hint = JStr(l, "hint"),
                            });
                        }
                    }
                    if (p.TryGetProperty("variants", out var variants) && variants.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var v in variants.EnumerateArray())
                        {
                            dto.Variants.Add(new VariantOption
                            {
                                Quant = JStr(v, "quant"),
                                Profile = JStr(v, "profile"),
                                Hint = JStr(v, "hint"),
                                License = JStr(v, "license"),
                                Repo = JStr(v, "repo"),
                                Note = JStr(v, "note"),
                                Available = JBool(v, "available"),
                                Downloadable = JBool(v, "downloadable"),
                                SizeGb = JDouble(v, "size_gb"),
                                MissingGb = JDouble(v, "missing_gb"),
                                DefaultLoop = JInt(v, "default_loop", 3),
                            });
                        }
                    }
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
            bool configurable = p.Configurable == "qwen4";
            string hay = (p.Name + " " + PrettyName(p.Name) + " " + p.Quant + " " + p.Model).ToLowerInvariant();
            if (configurable) hay += " qwen4 量子化 画像 loop vision";
            if (filter.Length > 0 && !hay.Contains(filter.ToLowerInvariant())) continue;
            bool loaded = _loadedProfile == p.Name && (_serverRunning || _serverStarting);
            bool starting = _loadedProfile == p.Name && _serverStarting;
            string sub = configurable
                ? "量子化・画像・loop・コンテキストを選択可能"
                : $"{p.Quant} · {p.Ctx:N0} ctx · {p.SizeGb:0.00} GB";
            string badge = !p.Available ? "missing" : starting ? "loading" : loaded ? "loaded" : configurable ? "設定可" : "local";
            var vm = new ProfileVm
            {
                Name = p.Name,
                Title = configurable ? "Qwen4 35B-A3B" : PrettyName(p.Name),
                Sub = sub,
                Badge = badge,
                DotBrush = !p.Available ? DimBrush : starting ? YellowBrush : loaded ? GreenBrush : AccentBrush,
                TitleBrush = p.Available ? TextBrush : MutedBrush,
                BadgeBg = !p.Available ? Br("#35252B") : starting ? Br("#3B3018") : loaded ? Br("#1F3A2B") : configurable ? Br("#2A2548") : Br("#252A38"),
                BadgeFg = !p.Available ? Br("#9C7C86") : starting ? YellowBrush : loaded ? GreenBrush : configurable ? AccentBrush : MutedBrush,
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
        UpdateQwen4ConfigPanel();
        UpdateContextOptions();
        UpdateModelDetails();
    }

    private void ModelList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressSelection) return;
        if (ModelList.SelectedItem is ProfileVm vm)
        {
            SelectProfile(_profiles.FirstOrDefault(p => p.Name == vm.Name));
        }
    }

    private VariantOption? ActiveVariant()
    {
        if (_selected == null || _selected.Configurable != "qwen4") return null;
        return (QuantBox?.SelectedItem as VariantOption) ?? _selected.Variants.FirstOrDefault();
    }

    private bool SelectedAvailable()
    {
        if (_selected == null) return false;
        if (_selected.Configurable == "qwen4") return ActiveVariant()?.Available == true;
        return _selected.Available;
    }

    private bool VisionEffective()
    {
        if (_selected == null) return false;
        if (_selected.Configurable == "qwen4")
            return _selected.Vision && VisionCheckBox?.IsChecked == true && ActiveVariant()?.Available == true;
        return _selected.Vision;
    }

    private void UpdateLoadButtonState()
    {
        if (LoadButton != null)
            LoadButton.IsEnabled = !_busy && !_serverRunning && !_serverStarting && SelectedAvailable();
    }

    private void UpdateQwen4ConfigPanel()
    {
        if (Qwen4ConfigPanel == null) return;
        bool on = _selected?.Configurable == "qwen4";
        Qwen4ConfigPanel.Visibility = on ? Visibility.Visible : Visibility.Collapsed;
        if (!on || _selected == null) return;
        var p = _selected;
        _qwen4Suppress = true;
        if (!_qwen4Initialized)
        {
            _qwen4Quant = p.DefaultVariant;
            var def = p.Variants.FirstOrDefault(v => v.Quant == p.DefaultVariant) ?? p.Variants.FirstOrDefault();
            if (def != null)
            {
                _qwen4Quant = def.Quant;
                _qwen4Loop = def.DefaultLoop > 0 ? def.DefaultLoop : p.DefaultLoop;
            }
            else
            {
                _qwen4Loop = p.DefaultLoop;
            }
            _qwen4Vision = p.DefaultVision;
            _qwen4Initialized = true;
        }
        QuantBox.ItemsSource = null;
        QuantBox.ItemsSource = p.Variants;
        var selVariant = p.Variants.FirstOrDefault(v => v.Quant == _qwen4Quant)
                         ?? p.Variants.FirstOrDefault(v => v.Quant == p.DefaultVariant)
                         ?? p.Variants.FirstOrDefault();
        if (selVariant != null)
        {
            _qwen4Quant = selVariant.Quant;
            QuantBox.SelectedItem = selVariant;
        }
        LoopBox.ItemsSource = null;
        LoopBox.ItemsSource = p.Loops;
        if (_qwen4Loop <= 0) _qwen4Loop = selVariant?.DefaultLoop ?? p.DefaultLoop;
        var selLoop = p.Loops.FirstOrDefault(l => l.Value == _qwen4Loop) ?? p.Loops.FirstOrDefault();
        if (selLoop != null)
        {
            _qwen4Loop = selLoop.Value;
            LoopBox.SelectedItem = selLoop;
        }
        VisionCheckBox.IsChecked = _qwen4Vision;
        _qwen4Suppress = false;
        UpdateQwen4Summary();
    }

    private void Qwen4Config_Changed(object sender, RoutedEventArgs e)
    {
        if (_qwen4Suppress || !_qwen4Ready) return;
        if (sender == QuantBox && QuantBox.SelectedItem is VariantOption v)
        {
            _qwen4Quant = v.Quant;
            _qwen4Loop = v.DefaultLoop;
            _qwen4Suppress = true;
            if (LoopBox?.ItemsSource is System.Collections.IEnumerable loops)
            {
                var items = loops.Cast<LoopOption>().ToList();
                var lo = items.FirstOrDefault(l => l.Value == _qwen4Loop) ?? items.FirstOrDefault();
                if (lo != null)
                {
                    _qwen4Loop = lo.Value;
                    LoopBox.SelectedItem = lo;
                }
            }
            _qwen4Suppress = false;
        }
        if (LoopBox?.SelectedItem is LoopOption l) _qwen4Loop = l.Value;
        if (VisionCheckBox != null) _qwen4Vision = VisionCheckBox.IsChecked == true;
        UpdateQwen4Summary();
        UpdateModelDetails();
    }

    private void UpdateQwen4Summary()
    {
        if (Qwen4SummaryText == null) return;
        if (_selected == null || _selected.Configurable != "qwen4")
        {
            Qwen4SummaryText.Text = "—";
            return;
        }
        var v = ActiveVariant();
        int ctx = (ContextBox?.SelectedItem as CtxOption)?.Value ?? _selected.Ctx;
        string loop = _qwen4Loop == 1 ? "loopなし" : $"loop {_qwen4Loop}";
        string mode = !_qwen4Vision ? "テキスト専用" : ctx >= 65536 ? "画像ロング（CPU mmproj）" : "画像ショート（GPU0 mmproj）";
        string tuned = (v?.Quant == "IQ2_XXS" && _qwen4Vision && ctx >= 65536 && _qwen4Loop == 1)
            ? "\ncache4608 · batch8192 · 高速化設定"
            : "";
        Qwen4SummaryText.Text = $"{v?.Quant ?? "—"} · {loop} · Vision {(_qwen4Vision ? "ON" : "OFF")}\n{ctx:N0} tokens · {mode}{tuned}";
    }

    private void UpdateWindowTitle(string? modelName = null, string? modelId = null)
    {
        string name = modelName ?? "";
        string id = modelId ?? "";
        if (name.Length == 0 && _selected != null)
        {
            if (_selected.Configurable == "qwen4")
            {
                var v = ActiveVariant();
                name = string.IsNullOrEmpty(v?.Quant) ? "Qwen4 35B-A3B" : $"Qwen4 35B-A3B · {v.Quant}";
                if (id.Length == 0) id = "qwen4-35b-a3b";
            }
            else
            {
                name = PrettyName(_selected.Name);
                if (id.Length == 0) id = _selected.Name;
            }
        }
        Title = name.Length > 0
            ? (id.Length > 0 ? $"HIKARI-K — {name} [{id}]" : $"HIKARI-K — {name}")
            : "HIKARI-K";
    }

    private void UpdateIdleTopBar()
    {
        if (_serverRunning || _serverStarting || _serverManaged || _selected == null) return;
        int ctx = (ContextBox?.SelectedItem as CtxOption)?.Value ?? _selected.Ctx;
        if (_selected.Configurable == "qwen4")
        {
            var v = ActiveVariant();
            string loop = _qwen4Loop == 1 ? "loopなし" : $"loop {_qwen4Loop}";
            string modelName = $"Qwen4 35B-A3B · {v?.Quant ?? "—"}";
            string modelId = "qwen4-35b-a3b";
            TopModelTitle.Text = modelName;
            TopModelId.Text = string.IsNullOrEmpty(v?.Profile)
                ? $"ID: {modelId}"
                : $"ID: {modelId}  ·  variant: {v.Profile}";
            UpdateWindowTitle(modelName, modelId);
            TopModelSub.Text = $"{loop} · Vision {(_qwen4Vision ? "ON" : "OFF")} · {ctx:N0} context · {v?.SizeGb:0.00} GB";
            TopCtxText.Text = $"{ctx:N0} ctx";
        }
        else
        {
            string modelName = PrettyName(_selected.Name);
            TopModelTitle.Text = modelName;
            TopModelId.Text = $"ID: {_selected.Name}";
            UpdateWindowTitle(modelName, _selected.Name);
            TopModelSub.Text = $"{_selected.Quant} · {_selected.Ctx:N0} context · {_selected.SizeGb:0.00} GB";
            TopCtxText.Text = $"{_selected.Ctx:N0} ctx";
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
        if (ContextHintText != null)
            ContextHintText.Text = _selected.Configurable == "qwen4"
                ? "画像は65,536で自動切替"
                : $"最大 {_selected.Ctx:N0}";
        UpdateContextInfo();
    }

    private void ContextBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        UpdateContextInfo();
        UpdateQwen4Summary();
        UpdateIdleTopBar();
    }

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
            UpdateLoadButtonState();
            return;
        }
        var p = _selected;
        if (p.Configurable == "qwen4")
        {
            var v = ActiveVariant();
            int ctx = (ContextBox?.SelectedItem as CtxOption)?.Value ?? p.Ctx;
            string q = v?.Quant ?? "—";
            string state = v == null ? "—" : v.Available ? "ローカル利用可能" : v.Downloadable ? $"未導入（ダウンロード {v.MissingGb:0.0} GB）" : "未導入";
            string loopLabel = _qwen4Loop == 1 ? "1 · なし" : _qwen4Loop == 2 ? "2 · 推奨" : "3 · 最深";
            string visionLabel = _qwen4Vision ? (p.Vision ? "ON（画像添付可）" : "ON（mmproj未導入）") : "OFF（テキスト専用）";
            string mode = !_qwen4Vision ? "テキスト専用" : ctx >= 65536 ? "画像ロング（CPU mmproj）" : "画像ショート（GPU0 mmproj）";
            ModelDetails.Text = $"Qwen4 35B-A3B\nモデルID: qwen4-35b-a3b\nバリアントID: {v?.Profile ?? "—"}\n量子化: {q} · {v?.SizeGb:0.00} GB\n状態: {state}\n\nloop: {loopLabel}\n画像: {visionLabel}\nコンテキスト: {ctx:N0} tokens\nモード: {mode}\n\nライセンス: {p.License}\n{v?.Hint}\n{p.Note}";
        }
        else
        {
            string visionText = p.Vision ? "Vision: 対応（画像添付可）" : "Vision: 未対応";
            ModelDetails.Text = $"{PrettyName(p.Name)}\nモデルID: {p.Name}\n{p.Model}\n\n{p.Quant} · {p.SizeGb:0.00} GB\n{visionText}\nLicense: {p.License}\n\n{p.Note}";
        }
        UpdateIdleTopBar();
        UpdateActionButton();
        UpdateImageUi();
        UpdateLoadButtonState();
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
        bool available, downloadable;
        double missing;
        if (_selected.Configurable == "qwen4")
        {
            var v = ActiveVariant();
            if (v == null)
            {
                ModelActionButton.Content = "No variant";
                ModelActionButton.IsEnabled = false;
                return;
            }
            available = v.Available;
            downloadable = v.Downloadable;
            missing = v.MissingGb;
        }
        else
        {
            available = _selected.Available;
            downloadable = _selected.Downloadable;
            missing = _selected.MissingGb;
        }
        if (available)
        {
            bool loaded = _loadedProfile == _selected.Name && (_serverRunning || _serverStarting);
            ModelActionButton.Content = loaded ? "Delete (eject first)" : "Delete local file";
            ModelActionButton.IsEnabled = !_busy && !loaded;
        }
        else if (downloadable)
        {
            ModelActionButton.Content = missing > 0 ? $"Download ({missing:0.0} GB)" : "Download";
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
            AttachImageButton.IsEnabled = !_busy && VisionEffective();
        if (!VisionEffective())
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
        if (!VisionEffective())
        {
            SidebarNotice.Text = "画像入力は Qwen4 の「画像入力（Vision）」をONにした場合のみ利用できます。";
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
        string actionName = _selected.Name;
        string displayName = PrettyName(_selected.Name);
        bool available = _selected.Available, downloadable = _selected.Downloadable;
        double sizeGb = _selected.SizeGb, missingGb = _selected.MissingGb;
        if (_selected.Configurable == "qwen4")
        {
            var v = ActiveVariant();
            if (v == null) return;
            actionName = v.Profile;
            displayName = $"Qwen4 35B-A3B {v.Quant}";
            available = v.Available;
            downloadable = v.Downloadable;
            sizeGb = v.SizeGb;
            missingGb = v.MissingGb;
        }
        if (available)
        {
            bool loaded = _loadedProfile == _selected.Name && (_serverRunning || _serverStarting);
            if (loaded)
            {
                SidebarNotice.Text = "Eject the model before deleting it.";
                return;
            }
            var confirm = MessageBox.Show(
                this,
                $"Delete {displayName} ({sizeGb:0.00} GB)?\n\n{_selected.Model}",
                "Delete model file",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning);
            if (confirm != MessageBoxResult.Yes) return;
            try
            {
                var d = await _api.PostAsync("/api/models/delete", new { profile = actionName });
                SidebarNotice.Text = $"Deleted {displayName} · freed {JDouble(d, "freed_gb"):0.00} GB";
                await LoadProfilesAsync();
            }
            catch (Exception ex)
            {
                SidebarNotice.Text = "Delete failed: " + ex.Message;
            }
        }
        else if (downloadable)
        {
            try
            {
                var d = await _api.PostAsync("/api/models/download", new { profile = actionName });
                if (d.TryGetProperty("download", out var dl)) SetDownloadFields(dl);
                SidebarNotice.Text = $"Downloading {displayName}…";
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
        if (Qwen4ConfigPanel != null) Qwen4ConfigPanel.IsEnabled = !busy;
        if (ContextBox != null) ContextBox.IsEnabled = !busy;
        UpdateLoadButtonState();
        SendButton.IsEnabled = !busy;
        UpdateActionButton();
        UpdateImageUi();
    }

    private async void LoadModel_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null || !SelectedAvailable() || _busy) return;
        int ctx = (ContextBox.SelectedItem as CtxOption)?.Value ?? _selected.Ctx;
        object body;
        string label;
        if (_selected.Configurable == "qwen4")
        {
            var v = ActiveVariant();
            if (v == null) return;
            body = new { profile = "qwen4-35b-a3b", ctx, quant = v.Quant, vision = _qwen4Vision, loop = _qwen4Loop };
            label = $"Qwen4 35B-A3B {v.Quant} · loop {_qwen4Loop} · Vision {(_qwen4Vision ? "ON" : "OFF")}";
        }
        else
        {
            body = new { profile = _selected.Name, ctx };
            label = PrettyName(_selected.Name);
        }
        SetBusy(true);
        SidebarNotice.Text = $"Loading {label} at {ctx:N0} ctx…";
        try
        {
            await _api.PostAsync("/api/server/start", body);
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
            JsonElement opts = s.TryGetProperty("options", out var optEl) && optEl.ValueKind == JsonValueKind.Object
                ? optEl : default;
            string loadedQuant = opts.ValueKind == JsonValueKind.Object ? JStr(opts, "quant") : "";
            int loadedLoop = opts.ValueKind == JsonValueKind.Object ? JInt(opts, "loop") : 0;
            bool loadedVision = opts.ValueKind == JsonValueKind.Object && JBool(opts, "vision");
            string loadedVariant = opts.ValueKind == JsonValueKind.Object ? JStr(opts, "variant_profile") : "";
            bool changed = (_loadedProfile != prof) || (_serverStarting != starting) || (_serverRunning != running);
            _serverRunning = running;
            _serverManaged = managed;
            _serverStarting = starting;
            _loadedProfile = prof.Length > 0 ? prof : _loadedProfile;
            _loadedQuant = running ? loadedQuant : "";
            _loadedLoop = running ? loadedLoop : 0;
            _loadedVision = running && loadedVision;

            if (running)
            {
                TopStatusText.Text = managed ? "Loaded" : "External server";
                TopStatusDot.Fill = GreenBrush;
                TopStatusPill.Background = Br("#1E3327");
                var p = _profiles.FirstOrDefault(x => x.Name == prof);
                bool qwen4Loaded = prof == "qwen4-35b-a3b" && loadedQuant.Length > 0;
                string loadedName = qwen4Loaded ? $"Qwen4 35B-A3B · {loadedQuant}" : (p != null ? PrettyName(p.Name) : prof);
                TopModelTitle.Text = loadedName;
                TopModelId.Text = prof.Length == 0
                    ? "ID: —"
                    : (qwen4Loaded && loadedVariant.Length > 0
                        ? $"ID: {prof}  ·  variant: {loadedVariant}"
                        : $"ID: {prof}");
                UpdateWindowTitle(loadedName, prof);
                if (qwen4Loaded)
                {
                    string loopTxt = loadedLoop == 1 ? "loopなし" : $"loop {loadedLoop}";
                    TopModelSub.Text = $"{loopTxt} · Vision {(loadedVision ? "ON" : "OFF")} · {(ctx > 0 ? ctx : p?.Ctx ?? 0):N0} context";
                }
                else
                {
                    TopModelSub.Text = $"{p?.Quant ?? "local"} · {(ctx > 0 ? ctx : p?.Ctx ?? 0):N0} context";
                }
                TopCtxText.Text = $"{(ctx > 0 ? ctx : p?.Ctx ?? 0):N0} ctx";
            }
            else if (starting)
            {
                TopStatusText.Text = "Loading…";
                TopStatusDot.Fill = YellowBrush;
                TopStatusPill.Background = Br("#3A2F17");
                TopModelTitle.Text = PrettyName(prof);
                TopModelId.Text = prof.Length > 0 ? $"ID: {prof}" : "ID: —";
                UpdateWindowTitle(PrettyName(prof), prof);
                TopModelSub.Text = "Loading model into VRAM…";
            }
            else
            {
                TopStatusText.Text = "Not loaded";
                TopStatusDot.Fill = MutedBrush;
                TopStatusPill.Background = Br("#202736");
                _loadedProfile = "";
                _loadedQuant = "";
                _loadedLoop = 0;
                _loadedVision = false;
                if (_selected != null)
                {
                    UpdateIdleTopBar();
                }
                else
                {
                    TopModelTitle.Text = "モデル未読み込み";
                    TopModelSub.Text = "左のサイドバーからローカルモデルを選択してください";
                    TopModelId.Text = "ID: —";
                    TopCtxText.Text = "—";
                    UpdateWindowTitle();
                }
            }

            if (starting) SidebarNotice.Text = $"Loading {PrettyName(prof)}…";
            else if (err.Length > 0) SidebarNotice.Text = "Error: " + err;
            else if (running) SidebarNotice.Text = prof == "qwen4-35b-a3b" && loadedQuant.Length > 0
                ? $"Loaded: Qwen4 35B-A3B {loadedQuant} · loop {loadedLoop} · Vision {(loadedVision ? "ON" : "OFF")} · {(ctx > 0 ? ctx : 0):N0} ctx"
                : $"Loaded: {PrettyName(prof)} · {(ctx > 0 ? ctx : 0):N0} ctx";
            else if (_selected != null && !SelectedAvailable()) SidebarNotice.Text = "Model file is missing.";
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

            UpdateLoadButtonState();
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
        if (hasImage && !VisionEffective())
        {
            SidebarNotice.Text = "画像入力は Qwen4 の「画像入力（Vision）」をONにした場合のみ利用できます。";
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
