// Starts the program with the Python that comes in the runtime folder.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Rocket League Porting Tool")]
[assembly: AssemblyProduct("Rocket League Porting Tool")]
[assembly: AssemblyDescription("Rocket League Porting Tool")]
[assembly: AssemblyVersion("@VERSION@.0")]
[assembly: AssemblyFileVersion("@VERSION@.0")]

static class Launcher
{
    const string Title = "Rocket League Porting Tool";

    static int Fail(string text)
    {
        MessageBox.Show(text, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }

    [STAThread]
    static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, "runtime", "pythonw.exe");
        if (!File.Exists(python) || !File.Exists(Path.Combine(root, "rlport", "__main__.py")))
            return Fail("Some files of the program are missing.\n\nKeep this .exe in its folder, next to \"runtime\" and \"rlport\". " +
                        "If you opened it inside a ZIP, extract the whole ZIP first.");
        var line = new StringBuilder("-m rlport");
        foreach (string a in args)
            line.Append(" \"").Append(a.TrimEnd('\\').Replace("\"", "\\\"")).Append('"');
        var start = new ProcessStartInfo(python, line.ToString()) { WorkingDirectory = root, UseShellExecute = false };
        try
        {
            using (var p = Process.Start(start))
            {
                // Stay a moment, so a failure to start is not silent.
                if (p.WaitForExit(6000) && p.ExitCode != 0)
                    return Fail("The program could not start (code " + p.ExitCode + ").\n\nDetails are in data\\logs, if they could be written.");
            }
        }
        catch (Exception e) { return Fail("The program could not start.\n\n" + e.Message); }
        return 0;
    }
}
