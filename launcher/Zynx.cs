// Zynx.exe - a tiny launcher, so Zynx starts with a double-click instead of a command.
//
// It does one thing: start  <folder of this exe>\.venv\Scripts\pythonw.exe  <folder>\main.py  with no console window,
// which is exactly the command autostart.py registers. Zynx itself stays in this folder: its settings, data, models and
// voices live here, and the code finds them relative to its own files. The exe finds the folder from its own location,
// so renaming the folder (jarvis -> zynx) or moving it needs no rebuild.
//
// Build:  scripts\build_launcher.ps1   (uses the C# compiler that ships with Windows; nothing to install)
//
// A second click while Zynx runs does nothing harmful (main.py has a single-instance guard); this launcher says so.
//
// Exit codes, for scripts and tests. ZYNX_LAUNCHER_QUIET=1 also turns the message boxes off.
//    0   started (or the check you asked for finished fine)
//   10   Zynx is already running
//   11   main.py or the Python environment was not found next to this exe
//   12   Windows would not start Python
//   other: the exit code Zynx ended with within the first seconds (3 = another Zynx holds the data folder)
using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

internal static class ZynxLauncher
{
    private const string Title = "Zynx";
    private const string MutexName = @"Local\ZynxSingleInstance";   // the name main.py's single-instance guard uses
    private const int EarlyExitWindowMs = 10000;                    // a start that is going to fail does so well inside this

    [STAThread]
    private static int Main(string[] args)
    {
        bool quiet = Environment.GetEnvironmentVariable("ZYNX_LAUNCHER_QUIET") == "1";
        string dir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
        string python = Path.Combine(dir, @".venv\Scripts\pythonw.exe");
        string script = Path.Combine(dir, "main.py");

        if (!File.Exists(python) || !File.Exists(script))
        {
            Say(quiet, MessageBoxIcon.Warning,
                "Zynx can't find its files.\n\nKeep Zynx.exe inside the Zynx folder (the one that has main.py and .venv). " +
                "For the Desktop, make a shortcut to it (right-click, Send to, Desktop) instead of moving it.");
            return 11;
        }

        // Only a plain start is checked. "Zynx.exe --check" or "--version" are fine next to a running Zynx.
        if (args.Length == 0 && IsRunning())
        {
            Say(quiet, MessageBoxIcon.Information,
                "Zynx is already running.\n\nLook for its icon next to the clock (click the ^ arrow if you don't see it).");
            return 10;
        }

        var start = new ProcessStartInfo
        {
            FileName = python,
            Arguments = Join(script, args),
            WorkingDirectory = dir,
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        Process zynx;
        try
        {
            zynx = Process.Start(start);
        }
        catch (Exception e)
        {
            Say(quiet, MessageBoxIcon.Warning, "Windows would not start Zynx.\n\n" + e.Message);
            return 12;
        }
        if (zynx == null)
        {
            Say(quiet, MessageBoxIcon.Warning, "Windows would not start Zynx.");
            return 12;
        }

        if (!zynx.WaitForExit(EarlyExitWindowMs))
        {
            return 0;                                        // still running after a few seconds: it started
        }
        int code = zynx.ExitCode;
        if (code == 0)
        {
            return 0;
        }
        if (code == 3)
        {
            Say(quiet, MessageBoxIcon.Warning,
                "Another copy of Zynx (or a Zynx script) is using Zynx's data folder.\n\nClose it, then open Zynx again.");
        }
        else
        {
            Say(quiet, MessageBoxIcon.Warning,
                "Zynx stopped right after starting (code " + code + ").\n\nThe reason is in logs\\crash.log inside the Zynx folder.");
        }
        return code;
    }

    private static bool IsRunning()
    {
        System.Threading.Mutex existing;
        if (!System.Threading.Mutex.TryOpenExisting(MutexName, out existing))
        {
            return false;
        }
        existing.Close();
        return true;
    }

    private static void Say(bool quiet, MessageBoxIcon icon, string text)
    {
        if (!quiet)
        {
            MessageBox.Show(text, Title, MessageBoxButtons.OK, icon);
        }
    }

    // main.py first, then whatever was typed after Zynx.exe, each quoted the way Windows programs expect.
    private static string Join(string first, string[] rest)
    {
        var sb = new StringBuilder(Quote(first));
        foreach (string a in rest)
        {
            sb.Append(' ').Append(Quote(a));
        }
        return sb.ToString();
    }

    private static string Quote(string s)
    {
        if (s.Length > 0 && s.IndexOfAny(new[] { ' ', '\t', '"' }) < 0)
        {
            return s;
        }
        var sb = new StringBuilder("\"");
        int slashes = 0;
        foreach (char c in s)
        {
            if (c == '\\')
            {
                slashes++;
                continue;
            }
            if (c == '"')
            {
                sb.Append('\\', slashes * 2 + 1).Append('"');
            }
            else
            {
                sb.Append('\\', slashes).Append(c);
            }
            slashes = 0;
        }
        sb.Append('\\', slashes * 2).Append('"');
        return sb.ToString();
    }
}
