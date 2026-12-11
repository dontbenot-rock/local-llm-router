# Small always-on-top progress window for local-llm cold loads. Works even when Windows
# notifications are disabled. Never takes focus. Reads updates from stdin (same protocol as toast.ps1):
#   u|<0..1>|<value text>|<status text>
#   done|<status text>      fill bar, show status, close after 4 s
#   fail|<status text>      show failure, close after 15 s
param([string]$Title = 'Cold loading models...', [string]$Body = '', [int]$Slot = 0)

Add-Type -ReferencedAssemblies System.Windows.Forms, System.Drawing -TypeDefinition @"
using System;
using System.Drawing;
using System.Threading;
using System.Windows.Forms;

public class LlmProgressForm : Form {
    Label title, body, status; ProgressBar bar; Panel accent;
    protected override bool ShowWithoutActivation { get { return true; } }
    protected override CreateParams CreateParams { get {
        var cp = base.CreateParams;
        cp.ExStyle |= 0x08000000 | 0x00000080 | 0x00000008; // NOACTIVATE | TOOLWINDOW | TOPMOST
        return cp; } }

    public LlmProgressForm(string t, string b, int slot) {
        FormBorderStyle = FormBorderStyle.None; ShowInTaskbar = false; TopMost = true;
        StartPosition = FormStartPosition.Manual;
        BackColor = Color.FromArgb(32, 32, 36); ForeColor = Color.Gainsboro;
        Size = new Size(380, 104); Font = new Font("Segoe UI", 9f);
        accent = new Panel { BackColor = Color.FromArgb(217, 119, 87), Bounds = new Rectangle(0, 0, 4, 104) };
        title = new Label { Text = t, Font = new Font("Segoe UI Semibold", 10f), ForeColor = Color.White,
                            Bounds = new Rectangle(16, 10, 350, 20) };
        body = new Label { Text = b, ForeColor = Color.Silver, Bounds = new Rectangle(16, 32, 350, 18) };
        bar = new ProgressBar { Bounds = new Rectangle(16, 56, 348, 12), Maximum = 1000, Style = ProgressBarStyle.Continuous };
        status = new Label { Text = "starting...", ForeColor = Color.Silver, Bounds = new Rectangle(16, 76, 350, 18) };
        Controls.AddRange(new Control[] { accent, title, body, bar, status });
        var wa = Screen.PrimaryScreen.WorkingArea;
        Location = new Point(wa.Right - Width - 16, wa.Bottom - (Height + 10) * (slot + 1) - 6);
        Click += (s, e) => Hide();
        foreach (Control c in Controls) c.Click += (s, e) => Hide();
    }

    void Set(double v, string text) {
        bar.Value = Math.Max(0, Math.Min(1000, (int)(v * 1000)));
        status.Text = text;
    }

    void CloseLater(int ms) {
        var t = new System.Windows.Forms.Timer { Interval = ms };
        t.Tick += (s, e) => { t.Stop(); Close(); };
        t.Start();
    }

    public void Pump() {
        new Thread(() => {
            string line;
            try {
                while ((line = Console.In.ReadLine()) != null) {
                    var p = line.Split('|');
                    if (p[0] == "u" && p.Length >= 4) {
                        double v; double.TryParse(p[1], System.Globalization.NumberStyles.Float,
                                                  System.Globalization.CultureInfo.InvariantCulture, out v);
                        BeginInvoke((Action)(() => Set(v, p[2] + "  -  " + p[3])));
                    } else if (p[0] == "done") {
                        BeginInvoke((Action)(() => { title.Text = "Models ready"; Set(1, p.Length > 1 ? p[1] : "done"); CloseLater(4000); }));
                        return;
                    } else if (p[0] == "fail") {
                        BeginInvoke((Action)(() => { title.Text = "Model load failed"; accent.BackColor = Color.IndianRed;
                                                     status.Text = p.Length > 1 ? p[1] : "failed"; CloseLater(15000); }));
                        return;
                    }
                }
            } catch { }
            try { BeginInvoke((Action)(() => CloseLater(500))); } catch { }
        }) { IsBackground = true }.Start();
    }
}
"@

[System.Windows.Forms.Application]::EnableVisualStyles()
$f = New-Object LlmProgressForm $Title, $Body, $Slot
$f.add_Shown({ $f.Pump() })
[System.Windows.Forms.Application]::Run($f)
