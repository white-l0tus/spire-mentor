// FrameLaneRulesTests.cs -- the Direct Frame Bridge lane's game-free rules
// (FrameLaneRules.cs): the frame_lane conf value, the kit folder, which game
// builds may load the kit, and the shadow-log record shape.

using System.Text.Json;
using SpireMentor;

internal static class FrameLaneRulesTests
{
    public static void Run(Action<string, string?, string?> check)
    {
        // frame_lane: off is the default and anything unknown is off (with a note).
        foreach (string? off in new[] { null, "", "  ", "off", "OFF", "false" })
        {
            check($"frame_lane '{off}' is off", FrameLaneRules.Parse(off, out string? n).ToString(), "Off");
            check($"frame_lane '{off}' has no note", n, null);
        }
        check("frame_lane shadow", FrameLaneRules.Parse(" Shadow ", out _).ToString(), "Shadow");
        check("frame_lane on", FrameLaneRules.Parse("on", out _).ToString(), "On");
        check("frame_lane unknown is off", FrameLaneRules.Parse("yes please", out string? note).ToString(), "Off");
        check("frame_lane unknown says so", (note != null && note.Contains("yes please")).ToString(), "True");

        // Kit folder: the conf wins, else the package's AlphaDefect data folder.
        check("kit dir from conf", FrameLaneRules.KitDir("/mods/SpireMentor", " /kits/k1 "), "/kits/k1");
        check("kit dir in the package", FrameLaneRules.KitDir("/mods/SpireMentor", null),
            Path.Combine("/mods/SpireMentor", "SimAdvisor", "data", "alphadefect", "kit"));
        check("kit dir unknown", FrameLaneRules.KitDir(null, "  "), null);

        // Only the kit's build and its hotfixes load it (user decision 9.3-6).
        check("kit build loads", FrameLaneRules.BuildMayLoadKit("v0.114.0").ToString(), "True");
        check("hotfix loads", FrameLaneRules.BuildMayLoadKit("v0.114.1").ToString(), "True");
        check("older build does not", FrameLaneRules.BuildMayLoadKit("v0.113.0").ToString(), "False");
        check("look-alike build does not", FrameLaneRules.BuildMayLoadKit("v0.1140.0").ToString(), "False");
        check("unknown build does not", FrameLaneRules.BuildMayLoadKit(null).ToString(), "False");

        // Shadow frame record = wire v6 `frame` (design appendix A) + ids and timings.
        string line = FrameLaneRules.FrameRecord(
            new DateTime(2026, 12, 7, 0, 0, 0, DateTimeKind.Utc), 412, 3, 1, 71, 3, 27, 305419896u,
            new byte[] { 1, 2, 3, 4 },
            new[]
            {
                new FrameLaneRules.HandleRow(2, 17, 3, null),
                new FrameLaneRules.HandleRow(3, null, 3, 1),
                new FrameLaneRules.HandleRow(1, null, null, null),
            },
            new[] { "Strike -> Forgotten", "Potion", "End turn" },
            12, 3, "full", 1.25, 1.9, true, true, Array.Empty<string>(), 0, 40);
        check("record is one line", line.Contains('\n').ToString(), "False");
        using JsonDocument doc = JsonDocument.Parse(line);
        JsonElement root = doc.RootElement;
        JsonElement frame = root.GetProperty("frame");
        JsonElement handles = frame.GetProperty("handles");
        check("record type", root.GetProperty("type").GetString(), "frame");
        check("record state_id", root.GetProperty("state_id").GetInt64().ToString(), "412");
        check("frame bytes as base64", frame.GetProperty("b64").GetString(), "AQIDBA==");
        check("frame crc32", frame.GetProperty("crc32").GetUInt32().ToString(), "305419896");
        check("frame counts", $"{frame.GetProperty("n_tok").GetInt32()}/{frame.GetProperty("n_cand").GetInt32()}", "71/3");
        check("handle count = candidates", handles.GetArrayLength().ToString(), "3");
        check("card handle", $"{handles[0].GetProperty("k").GetInt32()} {handles[0].GetProperty("card").GetUInt32()} {handles[0].GetProperty("tgt").GetUInt32()}", "2 17 3");
        check("card handle has no slot", handles[0].TryGetProperty("slot", out _).ToString(), "False");
        check("potion handle has no card", handles[1].TryGetProperty("card", out _).ToString(), "False");
        check("potion handle slot", handles[1].GetProperty("slot").GetInt32().ToString(), "1");
        check("end turn handle is kind only", string.Join(",", handles[2].EnumerateObject().Select(p => p.Name)), "k");
        check("combat uid", frame.GetProperty("combat").GetProperty("combat_uid").GetInt32().ToString(), "12");
        check("labels kept", frame.GetProperty("labels")[0].GetString(), "Strike -> Forgotten");
        check("purity in meta", root.GetProperty("meta").GetProperty("purity_ok").GetBoolean().ToString(), "True");

        string none = FrameLaneRules.FrameRecord(DateTime.UtcNow, -1, 0, 1, 1, 1, 27, 0u, Array.Empty<byte>(),
            new[] { new FrameLaneRules.HandleRow(1, null, null, null) }, new[] { "End turn" },
            null, 0, "partial", 0, 0, false, true, Array.Empty<string>(), 0, 1);
        using JsonDocument noneDoc = JsonDocument.Parse(none);
        check("no combat uid is null", noneDoc.RootElement.GetProperty("frame").GetProperty("combat").GetProperty("combat_uid").ValueKind.ToString(), "Null");

        string ev = FrameLaneRules.EventRecord(DateTime.UtcNow, "lane_off", new Dictionary<string, object?> { ["why"] = "kit refused" });
        using JsonDocument evDoc = JsonDocument.Parse(ev);
        check("event record", $"{evDoc.RootElement.GetProperty("type").GetString()}: {evDoc.RootElement.GetProperty("why").GetString()}", "lane_off: kit refused");
    }
}
