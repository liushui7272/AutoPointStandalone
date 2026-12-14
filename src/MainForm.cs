using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Windows.Forms;

namespace AutoPointStandalone;

internal sealed class MainForm : Form
{
    private readonly TextBox input = new() { ReadOnly = true, Dock = DockStyle.Fill };
    private readonly Label output = new() { AutoSize = true, Text = "输出：选择 .cmo3 文件后自动生成到同一目录" };
    private readonly Label dropTarget = new()
    {
        Text = "将 .cmo3 文件拖放到这里",
        Dock = DockStyle.Fill,
        TextAlign = ContentAlignment.MiddleCenter,
        Font = new Font("Microsoft YaHei UI", 15F),
        BorderStyle = BorderStyle.FixedSingle,
        AllowDrop = true,
        BackColor = Color.FromArgb(246, 248, 250)
    };

    private readonly TextBox density = NewNumber("1.0");
    private readonly TextBox ringDensity = NewNumber("1.0");
    private readonly CheckBox pinOuter = new() { Text = "固定外圈距离", AutoSize = true };
    private readonly TextBox outerMargin = NewNumber("8");
    private readonly CheckBox pinInner = new() { Text = "固定内圈深度", AutoSize = true };
    private readonly TextBox innerDepth = NewNumber("8");

    private readonly CheckBox strokeAuto = new() { Text = "自适应", Checked = true, AutoSize = true };
    private readonly TextBox strokeSpacing = NewNumber("");
    private readonly TextBox closedSpacing = NewNumber("");
    private readonly TextBox strokeMargin = NewNumber("");
    private readonly TextBox strokeMid = NewNumber("");
    private readonly CheckBox autoClosed = new() { Text = "自动识别封闭线稿", Checked = true, AutoSize = true };
    private readonly TextBox strokeTmax = NewNumber("6");
    private readonly TextBox strokeSmax = NewNumber("0.05");

    private readonly Button browse = new() { Text = "选择 .cmo3…", AutoSize = true };
    private readonly Button start = new() { Text = "开始布点", AutoSize = true, Enabled = false };
    private readonly Button scan = new() { Text = "开始扫描", AutoSize = true, Enabled = false };
    private readonly ProgressBar progress = new() { Style = ProgressBarStyle.Marquee, MarqueeAnimationSpeed = 25, Visible = false, Dock = DockStyle.Fill };
    private readonly TextBox log = new()
    {
        Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical,
        Dock = DockStyle.Fill, Font = new Font("Consolas", 9F)
    };
    private readonly ToolTip tips = new();
    private string? inputPath;
    private bool running;

    public MainForm()
    {
        Text = "自动布点";
        MinimumSize = new Size(850, 650);
        Size = new Size(1050, 760);
        StartPosition = FormStartPosition.CenterScreen;
        AllowDrop = true;
        BuildLayout();
        browse.Click += (_, _) => ChooseInput();
        start.Click += async (_, _) => await RunPlacementAsync();
        scan.Click += async (_, _) => await ScanMissingAsync();
        pinOuter.CheckedChanged += (_, _) => outerMargin.Enabled = pinOuter.Checked;
        pinInner.CheckedChanged += (_, _) => innerDepth.Enabled = pinInner.Checked;
        strokeAuto.CheckedChanged += (_, _) => SetStrokeGeometryEnabled(!strokeAuto.Checked);
        autoClosed.CheckedChanged += (_, _) => SetClosedThresholdsEnabled(!autoClosed.Checked);
        DragEnter += OnDragEnter;
        DragDrop += OnDragDrop;
        dropTarget.DragEnter += OnDragEnter;
        dropTarget.DragDrop += OnDragDrop;
        AddToolTips();
    }

    private static TextBox NewNumber(string value) => new() { Text = value, Width = 66 };

    private void BuildLayout()
    {
        var root = new TableLayoutPanel { Dock = DockStyle.Fill, Padding = new Padding(12), ColumnCount = 1, RowCount = 6 };
        root.RowStyles.Add(new RowStyle(SizeType.Absolute, 78));
        root.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        root.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        root.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        root.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        root.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        Controls.Add(root);
        root.Controls.Add(dropTarget, 0, 0);

        var fileRow = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2 };
        fileRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        fileRow.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        fileRow.Controls.Add(input, 0, 0);
        fileRow.Controls.Add(browse, 1, 0);
        root.Controls.Add(fileRow, 0, 1);
        root.Controls.Add(output, 0, 2);
        root.Controls.Add(BuildSettings(), 0, 3);

        var actionRow = new FlowLayoutPanel { Dock = DockStyle.Fill, FlowDirection = FlowDirection.LeftToRight };
        actionRow.Controls.Add(scan);
        actionRow.Controls.Add(start);
        progress.Width = 300;
        actionRow.Controls.Add(progress);
        root.Controls.Add(actionRow, 0, 4);
        root.Controls.Add(log, 0, 5);
    }

    private Control BuildSettings()
    {
        var settings = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 1,
            RowCount = 2
        };
        settings.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        settings.RowStyles.Add(new RowStyle(SizeType.AutoSize));

        var normal = new GroupBox
        {
            Text = "普通图层",
            Dock = DockStyle.Fill,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            Padding = new Padding(8)
        };
        var normalRows = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 4,
            RowCount = 2
        };
        for (var i = 0; i < 4; i++) normalRows.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 25));
        normalRows.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        normalRows.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        normalRows.Controls.Add(Field("内部密度", density, "×"), 0, 0);
        normalRows.Controls.Add(Field("内外圈密度", ringDensity, "×"), 1, 0);
        normalRows.Controls.Add(CheckField(pinOuter, outerMargin, "px"), 0, 1);
        normalRows.Controls.Add(CheckField(pinInner, innerDepth, "px"), 1, 1);
        outerMargin.Enabled = false;
        innerDepth.Enabled = false;
        normal.Controls.Add(normalRows);
        settings.Controls.Add(normal, 0, 0);

        var stroke = new GroupBox
        {
            Text = "线稿图层（细笔画 / 封闭线稿）",
            Dock = DockStyle.Fill,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            Padding = new Padding(8)
        };
        var strokeRows = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 5,
            RowCount = 2
        };
        for (var i = 0; i < 5; i++) strokeRows.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 20));
        strokeRows.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        strokeRows.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        strokeRows.Controls.Add(strokeAuto, 0, 0);
        strokeRows.Controls.Add(Field("细笔画密度", strokeSpacing, "px"), 1, 0);
        strokeRows.Controls.Add(Field("封闭线稿密度", closedSpacing, "px"), 2, 0);
        strokeRows.Controls.Add(Field("外圈距离", strokeMargin, "px"), 3, 0);
        strokeRows.Controls.Add(Field("内圈深度", strokeMid, "px"), 4, 0);
        strokeRows.Controls.Add(autoClosed, 0, 1);
        strokeRows.Controls.Add(Field("最大半宽", strokeTmax, "px"), 1, 1);
        strokeRows.Controls.Add(Field("实心度上限", strokeSmax, ""), 2, 1);
        SetStrokeGeometryEnabled(false);
        SetClosedThresholdsEnabled(false);
        stroke.Controls.Add(strokeRows);
        settings.Controls.Add(stroke, 0, 1);
        return settings;
    }

    private static Control Field(string label, TextBox box, string unit)
    {
        var panel = new FlowLayoutPanel { Dock = DockStyle.Fill, FlowDirection = FlowDirection.LeftToRight, WrapContents = false, AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(2, 5, 0, 0) };
        panel.Controls.Add(new Label { Text = label, AutoSize = true, Margin = new Padding(0, 5, 5, 0) });
        panel.Controls.Add(box);
        if (unit.Length > 0) panel.Controls.Add(new Label { Text = unit, AutoSize = true, Margin = new Padding(4, 5, 0, 0) });
        return panel;
    }

    private static Control CheckField(CheckBox check, TextBox box, string unit)
    {
        var panel = new FlowLayoutPanel { Dock = DockStyle.Fill, FlowDirection = FlowDirection.LeftToRight, WrapContents = false, AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Padding = new Padding(2, 5, 0, 0) };
        panel.Controls.Add(check);
        panel.Controls.Add(box);
        panel.Controls.Add(new Label { Text = unit, AutoSize = true, Margin = new Padding(4, 5, 0, 0) });
        return panel;
    }

    private void SetStrokeGeometryEnabled(bool enabled)
    {
        strokeSpacing.Enabled = enabled;
        closedSpacing.Enabled = enabled;
        strokeMargin.Enabled = enabled;
        strokeMid.Enabled = enabled;
    }

    private void SetClosedThresholdsEnabled(bool enabled)
    {
        strokeTmax.Enabled = enabled;
        strokeSmax.Enabled = enabled;
    }

    private void AddToolTips()
    {
        tips.SetToolTip(density, "普通图层内部网格密度倍数；1.0 为引擎默认，数值越大越密。");
        tips.SetToolTip(ringDensity, "普通图层内外圈密度倍数；1.0 为默认，数值越大越密。");
        tips.SetToolTip(pinOuter, "勾选后固定外圈与轮廓的距离；未勾选时沿用自适应默认值。");
        tips.SetToolTip(pinInner, "勾选后固定内圈向轮廓内部推进的距离；未勾选时沿用默认值。");
        tips.SetToolTip(strokeAuto, "自适应开启时，线稿间距和圈距由笔画尺寸自动计算，旁边的值不参与布点。");
        tips.SetToolTip(autoClosed, "自动按轮廓围出的空洞面积与墨迹面积识别封闭线稿；关闭后改用最大半宽和实心度上限。");
        tips.SetToolTip(strokeTmax, "关闭自动识别后，半宽小于该值的线稿才会使用封闭线稿布点方式。");
        tips.SetToolTip(strokeSmax, "关闭自动识别后，实心度低于该值的线稿才会使用封闭线稿布点方式。");
    }

    private void OnDragEnter(object? sender, DragEventArgs e)
    {
        if (!running && e.Data?.GetDataPresent(DataFormats.FileDrop) == true && e.Data.GetData(DataFormats.FileDrop) is string[] files && files.Any(IsCmo3))
            e.Effect = DragDropEffects.Copy;
        else
            e.Effect = DragDropEffects.None;
    }

    private void OnDragDrop(object? sender, DragEventArgs e)
    {
        if (e.Data?.GetData(DataFormats.FileDrop) is string[] files)
        {
            var file = files.FirstOrDefault(IsCmo3);
            if (file is not null) SetInput(file);
        }
    }

    private static bool IsCmo3(string path) => string.Equals(Path.GetExtension(path), ".cmo3", StringComparison.OrdinalIgnoreCase);

    private void ChooseInput()
    {
        using var dialog = new OpenFileDialog { Filter = "Cubism 工程 (*.cmo3)|*.cmo3", CheckFileExists = true, Multiselect = false };
        if (dialog.ShowDialog(this) == DialogResult.OK) SetInput(dialog.FileName);
    }

    private void SetInput(string path)
    {
        if (!IsCmo3(path) || !File.Exists(path))
        {
            MessageBox.Show(this, "请选择有效的 .cmo3 文件。", "自动布点", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        inputPath = Path.GetFullPath(path);
        input.Text = inputPath;
        start.Enabled = scan.Enabled = !running;
        output.Text = $"输出：{GetAvailableOutputPath(inputPath)}";
        AppendLog($"已载入：{inputPath}");
    }

    private static string GetAvailableOutputPath(string source)
    {
        var folder = Path.GetDirectoryName(source)!;
        var stem = Path.GetFileNameWithoutExtension(source);
        var candidate = Path.Combine(folder, stem + "_布点.cmo3");
        for (var i = 2; File.Exists(candidate); i++) candidate = Path.Combine(folder, $"{stem}_布点_{i}.cmo3");
        return candidate;
    }

    private async Task ScanMissingAsync()
    {
        if (running || inputPath is null) return;
        var source = inputPath;
        var engineDir = Path.Combine(AppContext.BaseDirectory, "engine");
        var python = Path.Combine(engineDir, "python", "python.exe");
        var script = Path.Combine(engineDir, "app", "scan_missing.py");
        var json = Path.Combine(Path.GetTempPath(), $"autopoint_scan_{Guid.NewGuid():N}.json");
        if (!File.Exists(python) || !File.Exists(script))
        {
            MessageBox.Show(this, "缺少扫描运行组件，请重新发布完整程序。", "自动布点", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return;
        }

        List<string>? selectedIds = null;
        running = true;
        browse.Enabled = start.Enabled = scan.Enabled = false;
        progress.Visible = true;
        AppendLog("[扫描] 正在查找仍为默认四点网格的图层……");
        try
        {
            var psi = new ProcessStartInfo(python)
            {
                UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8,
                WorkingDirectory = Path.Combine(engineDir, "app")
            };
            psi.Environment["PYTHONUTF8"] = "1";
            psi.Environment["PYTHONIOENCODING"] = "utf-8";
            psi.ArgumentList.Add(script);
            psi.ArgumentList.Add("--project"); psi.ArgumentList.Add(source);
            psi.ArgumentList.Add("--json"); psi.ArgumentList.Add(json);
            using var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
            process.OutputDataReceived += (_, e) => { if (e.Data is not null) BeginInvoke(new Action(() => AppendLog(e.Data))); };
            process.ErrorDataReceived += (_, e) => { if (e.Data is not null) BeginInvoke(new Action(() => AppendLog(e.Data))); };
            if (!process.Start()) throw new InvalidOperationException("无法启动扫描程序。");
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            await process.WaitForExitAsync();
            if (!File.Exists(json)) throw new InvalidOperationException($"扫描程序退出，代码：{process.ExitCode}");
            using var result = JsonDocument.Parse(await File.ReadAllTextAsync(json, Encoding.UTF8));
            var root = result.RootElement;
            if (root.TryGetProperty("error", out var error)) throw new InvalidOperationException(error.GetString() ?? "扫描失败。");
            var total = root.GetProperty("total").GetInt32();
            var candidates = root.GetProperty("candidates").EnumerateArray()
                .Select(item => new ScanCandidate(item.GetProperty("id").GetString() ?? "", item.GetProperty("name").GetString() ?? ""))
                .Where(item => item.Id.Length > 0)
                .ToList();
            AppendLog($"[扫描] 已检查 {total} 个图层，发现 {candidates.Count} 个仍为默认四点网格。");
            if (candidates.Count == 0)
            {
                MessageBox.Show(this, $"已扫描 {total} 个图层，没有发现仍为默认四点网格的图层。", "扫描完成", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            else
            {
                using var picker = new MissingMeshPicker(total, candidates);
                if (picker.ShowDialog(this) == DialogResult.OK) selectedIds = picker.SelectedIds;
            }
        }
        catch (Exception ex)
        {
            AppendLog($"[扫描失败] {ex.Message}");
            MessageBox.Show(this, ex.Message, "扫描失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            try { if (File.Exists(json)) File.Delete(json); } catch { }
            running = false;
            progress.Visible = false;
            browse.Enabled = true;
            start.Enabled = scan.Enabled = inputPath is not null;
        }
        if (selectedIds is { Count: > 0 }) await RunPlacementAsync(selectedIds);
    }
    private bool TryGetParameters(out List<string> args)
    {
        args = new List<string>();
        if (!TryReadNumber("内部密度", density, out var densityValue) || densityValue <= 0)
            return Invalid("内部密度必须是大于 0 的数字。");
        if (!TryReadNumber("内外圈密度", ringDensity, out var ringDensityValue) || ringDensityValue <= 0.05)
            return Invalid("内外圈密度必须大于 0.05。");

        args.Add("--density"); args.Add(Format(densityValue));
        if (Math.Abs(ringDensityValue - 1.0) > 1e-9)
        {
            args.Add("--ring-step"); args.Add(Format(50.0 / ringDensityValue));
        }
        if (pinOuter.Checked)
        {
            if (!TryReadNumber("固定外圈距离", outerMargin, out var value)) return false;
            args.Add("--outer-margin"); args.Add(Format(value));
        }
        if (pinInner.Checked)
        {
            if (!TryReadNumber("固定内圈深度", innerDepth, out var value)) return false;
            args.Add("--inner-depth"); args.Add(Format(value));
        }
        if (!strokeAuto.Checked)
        {
            if (!AddOptionalNumber(args, "--stroke-spacing", strokeSpacing, "细笔画密度")) return false;
            if (!AddOptionalNumber(args, "--closed-outline-spacing", closedSpacing, "封闭线稿密度")) return false;
            if (!AddOptionalNumber(args, "--stroke-margin", strokeMargin, "外圈距离")) return false;
            if (!AddOptionalNumber(args, "--stroke-mid-offset", strokeMid, "内圈深度")) return false;
        }
        if (!autoClosed.Checked)
        {
            if (!TryReadNumber("最大半宽", strokeTmax, out var maxThickness)) return false;
            if (!TryReadNumber("实心度上限", strokeSmax, out var maxSolidity)) return false;
            if (maxThickness <= 0 || maxSolidity < 0 || maxSolidity > 1)
                return Invalid("最大半宽必须大于 0，实心度上限必须在 0 到 1 之间。");
            args.Add("--stroke-max-thickness"); args.Add(Format(maxThickness));
            args.Add("--stroke-max-solidity"); args.Add(Format(maxSolidity));
            args.Add("--legacy-closed-outline");
        }
        return true;
    }

    private bool AddOptionalNumber(List<string> args, string option, TextBox box, string label)
    {
        if (string.IsNullOrWhiteSpace(box.Text)) return true;
        if (!TryReadNumber(label, box, out var value)) return false;
        args.Add(option); args.Add(Format(value));
        return true;
    }

    private bool TryReadNumber(string name, TextBox box, out double value)
    {
        if (double.TryParse(box.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out value) && double.IsFinite(value))
            return true;
        Invalid($"“{name}”请输入有效数字。");
        return false;
    }

    private static string Format(double value) => value.ToString("0.####", CultureInfo.InvariantCulture);

    private bool Invalid(string message)
    {
        MessageBox.Show(this, message, "参数有误", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        return false;
    }

    private async Task RunPlacementAsync(List<string>? onlyMeshIds = null)
    {
        if (running || inputPath is null) return;
        if (!TryGetParameters(out var parameters)) return;
        var source = inputPath;
        var finalOutput = GetAvailableOutputPath(source);
        var temporaryOutput = Path.Combine(Path.GetDirectoryName(finalOutput)!, $".{Path.GetFileNameWithoutExtension(finalOutput)}_{Guid.NewGuid():N}.tmp.cmo3");
        var engineDir = Path.Combine(AppContext.BaseDirectory, "engine");
        var python = Path.Combine(engineDir, "python", "python.exe");
        var script = Path.Combine(engineDir, "app", "rework_rings.py");
        if (!File.Exists(python) || !File.Exists(script))
        {
            MessageBox.Show(this, "缺少自动布点运行组件。请从完整发布包运行程序。", "自动布点", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return;
        }

        running = true;
        start.Enabled = scan.Enabled = browse.Enabled = false;
        progress.Visible = true;
        AppendLog("开始布点，请稍候……");
        try
        {
            var psi = new ProcessStartInfo(python) { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8, WorkingDirectory = Path.Combine(engineDir, "app") };
            psi.Environment["PYTHONUTF8"] = "1";
            psi.Environment["PYTHONIOENCODING"] = "utf-8";
            psi.ArgumentList.Add(script);
            psi.ArgumentList.Add("--project"); psi.ArgumentList.Add(source);
            psi.ArgumentList.Add("--out"); psi.ArgumentList.Add(temporaryOutput);
            foreach (var arg in parameters) psi.ArgumentList.Add(arg);
            if (onlyMeshIds is { Count: > 0 })
            {
                psi.ArgumentList.Add("--only");
                psi.ArgumentList.Add(string.Join(",", onlyMeshIds));
            }
            using var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
            process.OutputDataReceived += (_, e) => { if (e.Data is not null) BeginInvoke(new Action(() => AppendLog(e.Data))); };
            process.ErrorDataReceived += (_, e) => { if (e.Data is not null) BeginInvoke(new Action(() => AppendLog(e.Data))); };
            if (!process.Start()) throw new InvalidOperationException("无法启动布点引擎。");
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            await process.WaitForExitAsync();
            if (process.ExitCode != 0) throw new InvalidOperationException($"布点引擎退出，代码：{process.ExitCode}");
            if (!File.Exists(temporaryOutput) || new FileInfo(temporaryOutput).Length == 0) throw new InvalidOperationException("引擎没有生成有效输出文件。");
            File.Move(temporaryOutput, finalOutput);
            AppendLog($"布点完成：{finalOutput}");
            output.Text = $"已生成：{finalOutput}";
            MessageBox.Show(this, $"布点完成。\n\n{finalOutput}", "自动布点", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            try { if (File.Exists(temporaryOutput)) File.Delete(temporaryOutput); } catch { }
            AppendLog($"失败：{ex.Message}");
            MessageBox.Show(this, ex.Message, "自动布点失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            running = false;
            progress.Visible = false;
            browse.Enabled = true;
            start.Enabled = scan.Enabled = inputPath is not null;
        }
    }

    private void AppendLog(string text)
    {
        if (IsDisposed) return;
        log.AppendText(text + Environment.NewLine);
    }
}
internal sealed record ScanCandidate(string Id, string Name)
{
    public override string ToString() => $"{Name}  [{Id}]";
}

internal sealed class MissingMeshPicker : Form
{
    private readonly CheckedListBox candidates = new() { Dock = DockStyle.Fill, CheckOnClick = true, IntegralHeight = false };
    public List<string> SelectedIds => candidates.CheckedItems.Cast<ScanCandidate>().Select(item => item.Id).ToList();

    public MissingMeshPicker(int total, IReadOnlyList<ScanCandidate> items)
    {
        Text = "扫描漏布点";
        Size = new Size(620, 480);
        MinimumSize = new Size(520, 360);
        StartPosition = FormStartPosition.CenterParent;
        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, Padding = new Padding(10), ColumnCount = 1, RowCount = 3 };
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 32));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 42));
        layout.Controls.Add(new Label { Text = $"已扫描 {total} 个图层，以下 {items.Count} 个仍是默认网格。勾选要补布点的图层：", AutoSize = true, Dock = DockStyle.Fill }, 0, 0);
        foreach (var item in items) candidates.Items.Add(item, false);
        if (candidates.Items.Count > 0) candidates.SetItemChecked(0, true);
        layout.Controls.Add(candidates, 0, 1);
        var buttons = new FlowLayoutPanel { Dock = DockStyle.Fill, FlowDirection = FlowDirection.RightToLeft };
        var cancel = new Button { Text = "取消", DialogResult = DialogResult.Cancel, AutoSize = true };
        var place = new Button { Text = "补布点", DialogResult = DialogResult.OK, AutoSize = true };
        var all = new Button { Text = "全选", AutoSize = true };
        all.Click += (_, _) => { for (var i = 0; i < candidates.Items.Count; i++) candidates.SetItemChecked(i, true); };
        buttons.Controls.Add(cancel);
        buttons.Controls.Add(place);
        buttons.Controls.Add(all);
        layout.Controls.Add(buttons, 0, 2);
        Controls.Add(layout);
        AcceptButton = place;
        CancelButton = cancel;
    }
}



