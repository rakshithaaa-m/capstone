param([string]$dir, [string]$outDocx, [string]$outPdf)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
try {
  $d = $w.Documents.Open("$dir\out\chapters.docx")
  $r = $d.Content
  $f = $r.Find
  $null = $f.Execute("<<FRONT>>")
  if (-not $f.Found) { throw "marker not found" }
  $r.Text = ""
  $start = $r.Start
  $r.InsertFile("$dir\out\front38.docx")
  $b = $d.Range($start, $start)
  $b.InsertBreak(7)    # page break between certificate and declaration
  $c = $d.Range($start, $start)
  $c.InsertFile("$dir\out\front12.docx")
  foreach ($s in $d.Sections) {
    $s.PageSetup.PaperSize = 7          # wdPaperA4
    $s.PageSetup.TopMargin = 56.7; $s.PageSetup.BottomMargin = 56.7
    $s.PageSetup.LeftMargin = 56.7; $s.PageSetup.RightMargin = 56.7
  }
  $d.Repaginate()
  $null = $d.Fields.Update()
  $d.Repaginate()
  $null = $d.Fields.Update()
  $d.SaveAs2($outDocx, 16)
  $d.ExportAsFixedFormat($outPdf, 17)
  "pages " + $d.ComputeStatistics(2)
  "sections " + $d.Sections.Count
  $d.Close(0)
} finally { $w.Quit() }
