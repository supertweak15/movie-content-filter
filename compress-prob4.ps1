param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$jobs = @(
    [PSCustomObject]@{
        Name = "Rigoletto"
        Input = "D:\Movies\Rigoletto (1993) [480p] [DVDRip] [YTS MX]\Rigoletto 1993 480p DVDRip x264 AAC-[YTS MX]_1_prob4.mp4"
        Output = "D:\Movies\Rigoletto (1993) [480p] [DVDRip] [YTS MX]\Rigoletto 1993 AV1.mkv"
        Bitrate = "9500k"
        MaxRate = "12000k"
        Buffer = "24000k"
    },
    [PSCustomObject]@{
        Name = "The Gruffalos Child"
        Input = "D:\Movies\The Gruffalos Child (2011) [720p] [BluRay] [YTS MX]\The Gruffalos Child 2011 720p BluRay x264 AAC-[YTS MX]_3_prob4.mp4"
        Output = "D:\Movies\The Gruffalos Child (2011) [720p] [BluRay] [YTS MX]\The Gruffalos Child 2011 AV1.mkv"
        Bitrate = "9500k"
        MaxRate = "12000k"
        Buffer = "24000k"
    },
    [PSCustomObject]@{
        Name = "Twenty One Pilots"
        Input = "D:\Movies\Twenty One Pilots More Than We Ever Imagined\Twenty One Pilots More Than We Ever Imagined 2.Ia Prob4 Prob4.mp4"
        Output = "D:\Movies\Twenty One Pilots More Than We Ever Imagined\Twenty One Pilots More Than We Ever Imagined AV1.mkv"
        Bitrate = "8000k"
        MaxRate = "10000k"
        Buffer = "20000k"
    }
)

$reportPath = "E:\movie-content-filter\reports\prob4-av1-compression.csv"
New-Item -ItemType Directory -Force (Split-Path $reportPath -Parent) | Out-Null

$results = foreach ($job in $jobs) {
    Write-Host ""
    Write-Host "==================================================" -ForegroundColor Cyan
    Write-Host "Encoding: $($job.Name)" -ForegroundColor Cyan
    Write-Host "Input:    $($job.Input)"
    Write-Host "Output:   $($job.Output)"
    Write-Host "Bitrate:  $($job.Bitrate)"
    Write-Host "==================================================" -ForegroundColor Cyan

    if (-not (Test-Path -LiteralPath $job.Input)) {
        Write-Host "Input not found. Skipping." -ForegroundColor Red

        [PSCustomObject]@{
            Name = $job.Name
            Result = "INPUT_MISSING"
            OriginalGB = 0
            OutputGB = 0
            SavedGB = 0
            SourceDuration = 0
            OutputDuration = 0
            Difference = 0
            Input = $job.Input
            Output = $job.Output
        }

        continue
    }

    if ((Test-Path -LiteralPath $job.Output) -and -not $Force) {
        Write-Host "Output already exists. Skipping." -ForegroundColor Yellow

        [PSCustomObject]@{
            Name = $job.Name
            Result = "OUTPUT_EXISTS"
            OriginalGB = [math]::Round((Get-Item -LiteralPath $job.Input).Length / 1GB, 2)
            OutputGB = [math]::Round((Get-Item -LiteralPath $job.Output).Length / 1GB, 2)
            SavedGB = 0
            SourceDuration = 0
            OutputDuration = 0
            Difference = 0
            Input = $job.Input
            Output = $job.Output
        }

        continue
    }

    $sourceDuration = [double](& ffprobe `
        -v error `
        -show_entries format=duration `
        -of default=noprint_wrappers=1:nokey=1 `
        $job.Input
    )

    $startTime = Get-Date

    & ffmpeg `
        -y `
        -i $job.Input `
        -map 0:v:0 `
        -map "0:a?" `
        -map "0:s?" `
        -c:v av1_nvenc `
        -preset p7 `
        -tune hq `
        -rc vbr `
        -b:v $job.Bitrate `
        -maxrate $job.MaxRate `
        -bufsize $job.Buffer `
        -pix_fmt p010le `
        -c:a copy `
        -c:s copy `
        -map_metadata 0 `
        -map_chapters 0 `
        $job.Output

    $ffmpegCode = $LASTEXITCODE
    $elapsed = (Get-Date) - $startTime

    if ($ffmpegCode -ne 0 -or -not (Test-Path -LiteralPath $job.Output)) {
        Write-Host "Encoding failed with code $ffmpegCode." -ForegroundColor Red

        [PSCustomObject]@{
            Name = $job.Name
            Result = "ENCODE_FAILED"
            OriginalGB = [math]::Round((Get-Item -LiteralPath $job.Input).Length / 1GB, 2)
            OutputGB = 0
            SavedGB = 0
            SourceDuration = [math]::Round([double]$sourceDuration, 3)
            OutputDuration = 0
            Difference = 0
            ElapsedMinutes = [math]::Round($elapsed.TotalMinutes, 1)
            Input = $job.Input
            Output = $job.Output
        }

        continue
    }

    $outputDuration = & ffprobe `
        -v error `
        -show_entries format=duration `
        -of default=noprint_wrappers=1:nokey=1 `
        $job.Output
    

    $sourceSize = (Get-Item -LiteralPath $job.Input).Length
    $outputSize = (Get-Item -LiteralPath $job.Output).Length
    $difference = [math]::Abs([double]$sourceDuration - [double]$outputDuration)

    $result = if ($difference -le 1.0 -and $outputSize -gt 0) {
        "VERIFIED"
    }
    else {
        "NEEDS_REVIEW"
    }

    Write-Host ""
    Write-Host "Result:              $result" -ForegroundColor Green
    Write-Host "Original size GB:    $([math]::Round($sourceSize / 1GB, 2))"
    Write-Host "Output size GB:      $([math]::Round($outputSize / 1GB, 2))"
    Write-Host "Space saved GB:      $([math]::Round(($sourceSize - $outputSize) / 1GB, 2))"
    Write-Host "Duration difference: $([math]::Round($difference, 3)) seconds"
    Write-Host "Elapsed minutes:     $([math]::Round($elapsed.TotalMinutes, 1))"

    [PSCustomObject]@{
        Name = $job.Name
        Result = $result
        OriginalGB = [math]::Round($sourceSize / 1GB, 2)
        OutputGB = [math]::Round($outputSize / 1GB, 2)
        SavedGB = [math]::Round(($sourceSize - $outputSize) / 1GB, 2)
        SourceDuration = [math]::Round($sourceDuration, 3)
        OutputDuration = [math]::Round($outputDuration, 3)
        Difference = [math]::Round($difference, 3)
        ElapsedMinutes = [math]::Round($elapsed.TotalMinutes, 1)
        Input = $job.Input
        Output = $job.Output
    }
}

$results | Export-Csv $reportPath -NoTypeInformation -Encoding UTF8

Write-Host ""
Write-Host "================ Batch Summary ================" -ForegroundColor Cyan

$results |
    Select-Object Name,Result,OriginalGB,OutputGB,SavedGB,Difference,ElapsedMinutes |
    Format-Table -AutoSize

Write-Host ""
Write-Host "Report: $reportPath"
Write-Host "Original files were not deleted." -ForegroundColor Green

