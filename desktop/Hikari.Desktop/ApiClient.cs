using System.Net.Http;
using System.Text;
using System.Text.Json;

namespace Hikari.Desktop;

/// <summary>Tiny JSON client for the local HIKARI API sidecar.</summary>
public sealed class ApiClient
{
    private readonly HttpClient _http = new(new HttpClientHandler { UseProxy = false })
    {
        BaseAddress = new Uri(Sidecar.BaseUrl),
        Timeout = TimeSpan.FromMinutes(15),
    };

    public async Task<JsonElement> GetAsync(string path)
    {
        var r = await _http.GetAsync(path);
        var text = await r.Content.ReadAsStringAsync();
        using var doc = JsonDocument.Parse(text);
        EnsureOk(doc.RootElement, (int)r.StatusCode);
        return doc.RootElement.Clone();
    }

    public async Task<JsonElement> PostAsync(string path, object body)
    {
        var json = JsonSerializer.Serialize(body);
        using var content = new StringContent(json, Encoding.UTF8, "application/json");
        var r = await _http.PostAsync(path, content);
        var text = await r.Content.ReadAsStringAsync();
        using var doc = JsonDocument.Parse(text);
        EnsureOk(doc.RootElement, (int)r.StatusCode);
        return doc.RootElement.Clone();
    }

    private static void EnsureOk(JsonElement root, int status)
    {
        if (root.ValueKind == JsonValueKind.Object &&
            root.TryGetProperty("ok", out var ok) &&
            ok.ValueKind == JsonValueKind.False)
        {
            string err = root.TryGetProperty("error", out var e) ? e.GetString() ?? "request failed" : "request failed";
            throw new InvalidOperationException(err);
        }
        if (status >= 400)
            throw new InvalidOperationException($"HTTP {status}");
    }
}
