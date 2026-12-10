param([string]$Voice = "Microsoft Zira", [int]$Rate = 0)
Add-Type -AssemblyName System.Speech
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$wav = Join-Path $dir "wav"
New-Item -ItemType Directory -Force $wav | Out-Null
$lines = Get-Content (Join-Path $dir "says.json") -Raw | ConvertFrom-Json
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$durs = [ordered]@{}
foreach ($l in $lines) {
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.SelectVoice($Voice); $s.Rate = $Rate
  $p = Join-Path $wav ($l.id + ".wav")
  $s.SetOutputToWaveFile($p, $fmt); $s.Speak($l.say); $s.Dispose()
  $bytes = (Get-Item $p).Length - 44
  $durs[$l.id] = [math]::Round($bytes / 48000.0, 3)
}
$durs | ConvertTo-Json | Set-Content (Join-Path $wav "durations.json") -Encoding utf8
$total = ($durs.Values | Measure-Object -Sum).Sum
"lines: $($durs.Count)  total speech: $([math]::Round($total,1)) s"
