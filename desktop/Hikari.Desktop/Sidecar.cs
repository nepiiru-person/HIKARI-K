using System.Diagnostics;
using System.IO;
using System.Net.Http;

namespace Hikari.Desktop;

/// <summary>Starts the local Python API sidecar if it is not already running.</summary>
public sealed class Sidecar
{
    public const string BaseUrl = "http://127.0.0.1:8770";
    private Process? _proc;
    public bool Owned { get; private set; }
    public string? Root { get; private set; }
    private static readonly HttpClient PingClient = new(new HttpClientHandler { UseProxy = false })
    {
        Timeout = TimeSpan.FromSeconds(1.5),
    };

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
        var psi = new ProcessStartInfo
        {
            FileName = py,
            Arguments = "-m hikari.gui --host 127.0.0.1 --port 8770",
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
