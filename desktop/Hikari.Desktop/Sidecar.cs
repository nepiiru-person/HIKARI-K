using System.Diagnostics;
using System.IO;
using System.Net.Http;

namespace Hikari.Desktop;

/// <summary>Starts the local Python API sidecar if it is not already running.</summary>
public sealed class Sidecar
{
    public static int GuiPort { get; private set; } = 8770;
    public static int LlamaPort { get; private set; } = 8766;
    private static readonly int? OpenAiPortArg;
    public static string BaseUrl => $"http://127.0.0.1:{GuiPort}";
    private Process? _proc;
    public bool Owned { get; private set; }
    public string? Root { get; private set; }
    private static readonly HttpClient PingClient = new(new HttpClientHandler { UseProxy = false })
    {
        Timeout = TimeSpan.FromSeconds(1.5),
    };

    static Sidecar()
    {
        var args = Environment.GetCommandLineArgs();
        GuiPort = ParsePortOption(args, "--gui-port") ?? ParsePortOption(args, "--port")
                  ?? ParsePortEnv("HIKARI_GUI_PORT") ?? 8770;
        LlamaPort = ParsePortOption(args, "--llama-port")
                    ?? ParsePortEnv("HIKARI_LLAMA_PORT") ?? 8766;
        OpenAiPortArg = ParsePortOption(args, "--openai-port");
    }

    private static int? ParsePortOption(string[] args, string name)
    {
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            string? raw = null;
            if (arg == name && i + 1 < args.Length) raw = args[i + 1];
            else if (arg.StartsWith(name + "=", StringComparison.OrdinalIgnoreCase)) raw = arg[(name.Length + 1)..];
            if (raw != null && int.TryParse(raw, out int value) && value is >= 1 and <= 65535) return value;
        }
        return null;
    }

    private static int? ParsePortEnv(string name)
    {
        string? raw = Environment.GetEnvironmentVariable(name);
        return int.TryParse(raw, out int value) && value is >= 1 and <= 65535 ? value : null;
    }

    public static async Task<bool> PingAsync()
    {
        try
        {
            var r = await PingClient.GetAsync(BaseUrl + "/");
            return r.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    public async Task<bool> EnsureAsync()
    {
        if (await PingAsync()) return true;
        Root = FindRoot();
        if (Root is null) return false;
        var py = Path.Combine(Root, ".venv", "Scripts", "python.exe");
        if (!File.Exists(py)) py = "python";
        string sidecarArgs = $"-m hikari.gui --host 127.0.0.1 --port {GuiPort} --llama-port {LlamaPort}";
        if (OpenAiPortArg is int openAiPort) sidecarArgs += $" --openai-port {openAiPort}";
        var psi = new ProcessStartInfo
        {
            FileName = py,
            Arguments = sidecarArgs,
            WorkingDirectory = Root,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        psi.Environment["PYTHONPATH"] = Path.Combine(Root, "src");
        psi.Environment["HF_HOME"] = Path.Combine(Root, "datasets", "hf_cache");
        psi.Environment["PYTHONUTF8"] = "1";
        try
        {
            _proc = Process.Start(psi);
            Owned = true;
        }
        catch
        {
            return false;
        }
        for (int i = 0; i < 80; i++)
        {
            await Task.Delay(250);
            if (await PingAsync()) return true;
        }
        return false;
    }

    public void Stop()
    {
        if (!Owned || _proc is null) return;
        try
        {
            if (!_proc.HasExited) _proc.Kill(entireProcessTree: true);
        }
        catch { /* already gone */ }
        _proc = null;
        Owned = false;
    }

    private static string? FindRoot()
    {
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        while (d != null)
        {
            if (File.Exists(Path.Combine(d.FullName, "src", "hikari", "gui.py")) &&
                File.Exists(Path.Combine(d.FullName, "src", "hikari", "profiles.py")))
                return d.FullName;
            d = d.Parent;
        }
        var env = Environment.GetEnvironmentVariable("HIKARI_ROOT");
        return env != null && Directory.Exists(env) ? env : null;
    }
}
