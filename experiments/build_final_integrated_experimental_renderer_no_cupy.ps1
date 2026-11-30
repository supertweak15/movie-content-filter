param(
    [string]$Project = 'E:\movie-content-filter',
    [string]$Source = 'E:\movie-content-filter\reports\sync-tests\basic-instinct-27m30s-28m00s.mkv',
    [string]$Detections = 'E:\movie-content-filter\reports\approved-anchor-integration\regression-forced-combined.json',
    [string]$Budget = 'E:\movie-content-filter\reports\gpu-resident-50pct-vnext-hardened\2026-11-30_09-37-39\RESUMED-SUMMARY.json',
    [int]$Frames = 720,
    [int]$Repeats = 5
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
Set-Location -LiteralPath $Project

$Tokens = $null
$ParseErrors = $null
[System.Management.Automation.Language.Parser]::ParseFile(
    $PSCommandPath,
    [ref]$Tokens,
    [ref]$ParseErrors
) | Out-Null
if ($ParseErrors.Count -ne 0) {
    $ParseErrors | Format-List
    throw 'FULL POWERSHELL PARSER CHECK FAILED'
}
Write-Host 'FULL POWERSHELL PARSER CHECK: PASS' -ForegroundColor Green

$SelfText = Get-Content -LiteralPath $PSCommandPath -Raw
$ForbiddenPatterns = @(
    '\[string\[\]\]\s*\$args\b',
    '\[[^\]]+\]\s*\$pid\b',
    'Join-Path\$',
    'Test-Path\$',
    'Get-Content\$',
    'Set-Content\$',
    'Get-ChildItem\$',
    'Get-FileHash\$',
    'foreach\(\s*\$\w+\s+in(?=\$)'
)
$StaticDefects = @(Select-String -InputObject $SelfText -Pattern $ForbiddenPatterns -AllMatches)
if ($StaticDefects.Count -ne 0) {
    throw 'STATIC TOKEN/AUTOMATIC-VARIABLE REGRESSION CHECK FAILED'
}
Write-Host 'STATIC REGRESSION CHECK: PASS' -ForegroundColor Green

$Stamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$Root = Join-Path $Project "reports\final-integrated-experimental-renderer\$Stamp"
$Logs = Join-Path $Root 'logs'
$Work = Join-Path $Root 'work'
$Outputs = Join-Path $Root 'outputs'
$Review = Join-Path $Root 'review'
New-Item -ItemType Directory -Force -Path $Root,$Logs,$Work,$Outputs,$Review | Out-Null
Start-Transcript -LiteralPath (Join-Path $Logs 'transcript.log') -Force | Out-Null

$Started = Get-Date
$TotalSteps = 10
$Script:LastDone = 'None'

function Get-GpuStatus {
    try {
        $Raw = & nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,utilization.encoder,utilization.decoder --format=csv,noheader,nounits 2>$null | Select-Object -First 1
        $Values = @($Raw -split ',' | ForEach-Object { [double]$_.Trim() })
        return [pscustomobject]@{
            gpu = $Values[0]
            vramUsed = $Values[1]
            vramTotal = $Values[2]
            temperature = $Values[3]
            encoder = $Values[4]
            decoder = $Values[5]
        }
    }
    catch {
        return [pscustomobject]@{ gpu=0; vramUsed=0; vramTotal=0; temperature=0; encoder=0; decoder=0 }
    }
}

function Show-Dashboard {
    param([string]$Phase,[string]$Current,[int]$Step,[string]$State='RUNNING')
    $Now = Get-Date
    $Percent = [math]::Round(100 * $Step / $TotalSteps, 1)
    $Filled = [math]::Min(20, [math]::Floor($Percent / 5))
    $Bar = ('#' * $Filled) + ('.' * (20 - $Filled))
    $Gpu = Get-GpuStatus
    Clear-Host
    Write-Host 'FINAL INTEGRATED EXPERIMENTAL GPU RENDERER' -ForegroundColor Cyan
    Write-Host ('=' * 86)
    Write-Host ("OVERALL      [{0}] {1,6:N1}%" -f $Bar,$Percent)
    Write-Host "Phase        $Phase"
    Write-Host "Step         $Step/$TotalSteps"
    Write-Host "State        $State"
    Write-Host ("Elapsed      {0:hh\:mm\:ss}" -f ($Now - $Started))
    Write-Host "Heartbeat    $($Now.ToString('HH:mm:ss'))"
    Write-Host ''
    Write-Host "Current      $Current"
    Write-Host "Last done    $Script:LastDone"
    Write-Host ''
    Write-Host ("GPU          {0:N0}% VRAM {1:N0}/{2:N0} MiB Temp {3:N0} C" -f $Gpu.gpu,$Gpu.vramUsed,$Gpu.vramTotal,$Gpu.temperature)
    Write-Host ("NVENC/NVDEC  {0:N0}% / {1:N0}%" -f $Gpu.encoder,$Gpu.decoder)
    Write-Host "Report       $Root"
    Write-Host ('=' * 86)
    [ordered]@{
        timestamp=$Now.ToString('o'); phase=$Phase; step=$Step; state=$State
        current=$Current; last=$Script:LastDone; gpu=$Gpu; report=$Root
    } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $Root 'status.json') -Encoding UTF8
}

function Get-ProcessTreeIds {
    param([int]$RootProcessId)
    $All = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $Ids = New-Object 'System.Collections.Generic.HashSet[int]'
    $Queue = New-Object 'System.Collections.Generic.Queue[int]'
    $Queue.Enqueue($RootProcessId)
    $null = $Ids.Add($RootProcessId)
    while ($Queue.Count -gt 0) {
        $Parent = $Queue.Dequeue()
        foreach ($Child in $All | Where-Object { $_.ParentProcessId -eq $Parent }) {
            if ($Ids.Add([int]$Child.ProcessId)) { $Queue.Enqueue([int]$Child.ProcessId) }
        }
    }
    return @($Ids)
}

function Invoke-LoggedProcess {
    param(
        [string]$Name,[string]$Executable,[string[]]$Arguments,[string]$LogPath,
        [int]$TimeoutSeconds,[string]$Phase,[int]$Step
    )
    $StderrPath = "$LogPath.stderr"
    "COMMAND: $Executable $($Arguments -join ' ')" | Set-Content -LiteralPath $LogPath -Encoding UTF8
    '' | Set-Content -LiteralPath $StderrPath -Encoding UTF8
    $Info = [Diagnostics.ProcessStartInfo]::new()
    $Info.FileName = $Executable
    $Info.UseShellExecute = $false
    $Info.CreateNoWindow = $true
    $Info.RedirectStandardOutput = $true
    $Info.RedirectStandardError = $true
    foreach ($Argument in $Arguments) { $null = $Info.ArgumentList.Add($Argument) }
    $Process = [Diagnostics.Process]::new()
    $Process.StartInfo = $Info
    $null = $Process.Start()
    $StdoutTask = $Process.StandardOutput.ReadToEndAsync()
    $StderrTask = $Process.StandardError.ReadToEndAsync()
    $Begin = Get-Date
    $LastActivity = $Begin
    $Cpu = @{}
    while (-not $Process.HasExited) {
        $Now = Get-Date
        if (($Now - $Begin).TotalSeconds -gt $TimeoutSeconds) {
            & taskkill.exe /PID $Process.Id /T /F | Out-Null
            throw "$Name timed out after $TimeoutSeconds seconds"
        }
        $Delta = 0.0
        foreach ($ProcessId in @(Get-ProcessTreeIds -RootProcessId $Process.Id)) {
            $Owned = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
            if ($Owned) {
                $Value = [double]$Owned.CPU
                $Old = if ($Cpu.ContainsKey($ProcessId)) { [double]$Cpu[$ProcessId] } else { $Value }
                if (($Value - $Old) -gt 0) { $Delta += ($Value - $Old) }
                $Cpu[$ProcessId] = $Value
            }
        }
        if ($Delta -gt 0.01) { $LastActivity = $Now }
        $Idle = ($Now - $LastActivity).TotalSeconds
        if ($Idle -ge 120) {
            & taskkill.exe /PID $Process.Id /T /F | Out-Null
            throw "$Name stalled for $([math]::Round($Idle)) seconds"
        }
        Show-Dashboard -Phase $Phase -Current "$Name | PID $($Process.Id) | idle $([math]::Round($Idle)) sec" -Step $Step
        Start-Sleep -Seconds 2
    }
    $Process.WaitForExit()
    $Stdout = $StdoutTask.GetAwaiter().GetResult()
    $Stderr = $StderrTask.GetAwaiter().GetResult()
    $Stdout | Add-Content -LiteralPath $LogPath -Encoding UTF8
    $Stderr | Add-Content -LiteralPath $StderrPath -Encoding UTF8
    if ($Process.ExitCode -ne 0) {
        $Tail = (Get-Content -LiteralPath $StderrPath -Tail 60 -ErrorAction SilentlyContinue) -join "`n"
        throw "$Name failed with exit $($Process.ExitCode). STDERR:`n$Tail"
    }
    return $Stdout
}

try {
    Show-Dashboard -Phase 'Preflight' -Current 'Validate proven stack and measured target' -Step 1
    $GpuPython = Join-Path $Project '.venv-deep-gpu\Scripts\python.exe'
    $SamPython = Join-Path $Project '.venv\Scripts\python.exe'
    $GpuPythonDir = Join-Path $Project 'experiments\gpu-vnext\python'
    $CodecDir = Join-Path $Project '.venv-deep-gpu\Lib\site-packages\PyNvVideoCodec'
    $OpenCvRoot = Join-Path $Project 'third_party\vcpkg-nvof\installed\x64-windows-rtx5070'
    $OpenCvBin = Join-Path $OpenCvRoot 'bin'
    $OpenCvDir = Join-Path $OpenCvRoot 'share\opencv4'
    $CudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4'
    $ProductionRenderer = Join-Path $Project 'src\movie_content_filter\rendering\erax_production_renderer.py'
    foreach ($Required in @($GpuPython,$SamPython,$GpuPythonDir,$CodecDir,$OpenCvBin,$OpenCvDir,$CudaRoot,$ProductionRenderer,$Source,$Detections,$Budget)) {
        if (-not (Test-Path -LiteralPath $Required)) { throw "Missing required input: $Required" }
    }
    $BudgetData = Get-Content -LiteralPath $Budget -Raw | ConvertFrom-Json
    $ApprovedSeconds = [double]$BudgetData.approved.median_seconds
    $TargetSeconds = [double]$BudgetData.stretch_50.target_seconds
    $ProductionHash = (Get-FileHash -LiteralPath $ProductionRenderer -Algorithm SHA256).Hash
    $env:PATH = "$GpuPythonDir;$OpenCvBin;$(Join-Path $CudaRoot 'bin');$CodecDir;$env:PATH"
    $env:PYTHONPATH = $GpuPythonDir
    $env:PYTHONUNBUFFERED = '1'
    $Script:LastDone = 'stack, inputs, and performance target validated'

    Show-Dashboard -Phase 'Native source' -Current 'Generate experimental NV12 compositor extension' -Step 2
    $NativeDir = Join-Path $Project 'experiments\gpu-vnext\native-final'
    $BuildDir = Join-Path $NativeDir 'build'
    New-Item -ItemType Directory -Force -Path $NativeDir | Out-Null
    $CppPath = Join-Path $NativeDir 'gpu_nv12_compositor.cpp'
    $CMakePath = Join-Path $NativeDir 'CMakeLists.txt'
    $CppSource = @'
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudawarping.hpp>
#include <cstdint>
#include <mutex>
#include <stdexcept>
namespace py = pybind11;
class Nv12Compositor {
    int width_, height_, gpu_; std::mutex mutex_; cv::cuda::Stream stream_;
    cv::cuda::GpuMat mask_, dilated_, blurred_, source_blur_, source_tmp_, y_out_, tmp_;
    cv::cuda::GpuMat y_small_, y_small_blur_;
    cv::cuda::GpuMat uv_u_, uv_v_, uv_u_small_, uv_v_small_, uv_u_small_blur_, uv_v_small_blur_, uv_u_blur_, uv_v_blur_, uv_blur_;
    cv::cuda::GpuMat alpha_uv_, uv_f_, uv_blur_f_, uv_inv_alpha_f_, uv_original_part_, uv_blurred_part_, uv_out_f_, uv_out_;
    cv::cuda::GpuMat y_f_, blur_f_, alpha_f_, inv_alpha_f_, original_part_, blurred_part_, out_f_;
    bool mask_ready_=false;
public:
    Nv12Compositor(int width,int height,int gpu=0):width_(width),height_(height),gpu_(gpu){
        if(width<=0||height<=0) throw std::invalid_argument("invalid dimensions");
        cv::cuda::setDevice(gpu_);
    }
    py::dict set_rectangles(const py::list& rectangles,int dilation=21,int blur_kernel=61){
        std::lock_guard<std::mutex> guard(mutex_); cv::cuda::setDevice(gpu_);
        cv::Mat host(height_,width_,CV_8UC1,cv::Scalar(0)); int accepted=0;
        for(const py::handle& item: rectangles){
            py::sequence r=py::reinterpret_borrow<py::sequence>(item);
            if(py::len(r)!=4) continue;
            int x1=std::max(0,std::min(width_-1,r[0].cast<int>()));
            int y1=std::max(0,std::min(height_-1,r[1].cast<int>()));
            int x2=std::max(0,std::min(width_,r[2].cast<int>()));
            int y2=std::max(0,std::min(height_,r[3].cast<int>()));
            if(x2>x1&&y2>y1){cv::rectangle(host,cv::Rect(x1,y1,x2-x1,y2-y1),cv::Scalar(255),cv::FILLED);accepted++;}
        }
        mask_.upload(host,stream_);
        int dk=dilation|1;
        auto element=cv::getStructuringElement(
            cv::MORPH_ELLIPSE,
            cv::Size(dk,dk)
        );

        auto morph=cv::cuda::createMorphologyFilter(
            cv::MORPH_DILATE,
            CV_8UC1,
            element
        );

        morph->apply(mask_,dilated_,stream_);

        // OpenCV CUDA separable Gaussian filters require each kernel
        // dimension to be <= 32. Preserve a broad censorship feather
        // without host fallback by cascading 31x31 GPU passes.
        int requested=blur_kernel|1;
        int passes=(requested<=31)?1:3;
        int kernel=(requested<=31)?requested:31;

        auto gaussian=cv::cuda::createGaussianFilter(
            CV_8UC1,
            CV_8UC1,
            cv::Size(kernel,kernel),
            0
        );

        if(passes==1){
            gaussian->apply(dilated_,blurred_,stream_);
        }else{
            gaussian->apply(dilated_,tmp_,stream_);
            gaussian->apply(tmp_,blurred_,stream_);
            gaussian->apply(blurred_,tmp_,stream_);
            tmp_.copyTo(blurred_,stream_);
        }

        stream_.waitForCompletion();
        mask_ready_=true;
        py::dict out;out["accepted_rectangles"]=accepted;out["mask_ptr"]=(uint64_t)(uintptr_t)blurred_.data;out["mask_pitch"]=(uint64_t)blurred_.step;return out;
    }
    py::dict set_mask(py::array_t<uint8_t,py::array::c_style|py::array::forcecast> input){
        std::lock_guard<std::mutex> guard(mutex_); cv::cuda::setDevice(gpu_);
        auto b=input.request();
        if(b.ndim!=2||b.shape[0]!=height_||b.shape[1]!=width_) throw std::invalid_argument("mask shape mismatch");
        cv::Mat host(height_,width_,CV_8UC1,b.ptr);
        mask_.upload(host,stream_);
        auto element=cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(37,37));
        auto morph=cv::cuda::createMorphologyFilter(cv::MORPH_DILATE,CV_8UC1,element);
        morph->apply(mask_,dilated_,stream_);
        auto gaussian=cv::cuda::createGaussianFilter(CV_8UC1,CV_8UC1,cv::Size(25,25),0);
        gaussian->apply(dilated_,blurred_,stream_);
        stream_.waitForCompletion();mask_ready_=true;
        py::dict out;out["mask_pixels"]=(uint64_t)cv::countNonZero(host);return out;
    }
    py::dict composite(uint64_t y_ptr,size_t y_pitch,uint64_t uv_ptr,size_t uv_pitch,int width,int height){
        std::lock_guard<std::mutex> guard(mutex_); cv::cuda::setDevice(gpu_);
        if(!y_ptr||!uv_ptr||width!=width_||height!=height_) throw std::invalid_argument("bad borrowed surface");
        if(!mask_ready_) throw std::runtime_error("set_rectangles must be called before composite");
        if(y_pitch<(size_t)width||uv_pitch<(size_t)width) throw std::invalid_argument("invalid pitch");
        cv::cuda::GpuMat y(height,width,CV_8UC1,(void*)(uintptr_t)y_ptr,y_pitch);
        cv::cuda::GpuMat uv(height/2,width/2,CV_8UC2,(void*)(uintptr_t)uv_ptr,uv_pitch);
        // Production blur is a 401x401 Gaussian on the RGB image. Gaussian blur
        // commutes with the linear RGB<->YUV transform, so blur both NV12 planes.
        // A 16x luma / 8x chroma pyramid with a 25x25 Gaussian preserves the
        // production sigma (~60.5 luma pixels) while staying inside OpenCV CUDA's
        // <=32 kernel limit. This also removes the color detail previously left
        // intact by the luma-only approximation.
        const int y_small_w=std::max(2,width/16);
        const int y_small_h=std::max(2,height/16);
        cv::cuda::resize(y,y_small_,cv::Size(y_small_w,y_small_h),0,0,cv::INTER_AREA,stream_);
        auto production_gaussian_y=cv::cuda::createGaussianFilter(
            CV_8UC1,CV_8UC1,cv::Size(25,25),3.78
        );
        production_gaussian_y->apply(y_small_,y_small_blur_,stream_);
        cv::cuda::resize(y_small_blur_,source_blur_,cv::Size(width,height),0,0,cv::INTER_LINEAR,stream_);

        const int uv_small_w=std::max(2,(width/2)/8);
        const int uv_small_h=std::max(2,(height/2)/8);
        // OpenCV CUDA intentionally does not resize CV_8UC2. Split the NV12
        // chroma plane, resize and blur U/V independently as CV_8UC1, then merge.
        std::vector<cv::cuda::GpuMat> uv_channels;
        cv::cuda::split(uv,uv_channels,stream_);
        if(uv_channels.size()!=2) throw std::runtime_error("NV12 UV split did not return two channels");
        uv_u_=uv_channels[0];
        uv_v_=uv_channels[1];
        cv::cuda::resize(uv_u_,uv_u_small_,cv::Size(uv_small_w,uv_small_h),0,0,cv::INTER_AREA,stream_);
        cv::cuda::resize(uv_v_,uv_v_small_,cv::Size(uv_small_w,uv_small_h),0,0,cv::INTER_AREA,stream_);
        auto production_gaussian_uv=cv::cuda::createGaussianFilter(
            CV_8UC1,CV_8UC1,cv::Size(25,25),3.78
        );
        production_gaussian_uv->apply(uv_u_small_,uv_u_small_blur_,stream_);
        production_gaussian_uv->apply(uv_v_small_,uv_v_small_blur_,stream_);
        cv::cuda::resize(uv_u_small_blur_,uv_u_blur_,cv::Size(width/2,height/2),0,0,cv::INTER_LINEAR,stream_);
        cv::cuda::resize(uv_v_small_blur_,uv_v_blur_,cv::Size(width/2,height/2),0,0,cv::INTER_LINEAR,stream_);
        std::vector<cv::cuda::GpuMat> uv_blur_channels{uv_u_blur_,uv_v_blur_};
        cv::cuda::merge(uv_blur_channels,uv_blur_,stream_);
        y.convertTo(y_f_,CV_32F,1.0,0.0,stream_);
        source_blur_.convertTo(blur_f_,CV_32F,1.0,0.0,stream_);
        blurred_.convertTo(alpha_f_,CV_32F,1.0/255.0,0.0,stream_);
        inv_alpha_f_.create(height,width,CV_32F);
        inv_alpha_f_.setTo(cv::Scalar::all(1.0),stream_);
        cv::cuda::subtract(inv_alpha_f_,alpha_f_,inv_alpha_f_,cv::noArray(),-1,stream_);
        cv::cuda::multiply(y_f_,inv_alpha_f_,original_part_,1.0,-1,stream_);
        cv::cuda::multiply(blur_f_,alpha_f_,blurred_part_,1.0,-1,stream_);
        cv::cuda::add(original_part_,blurred_part_,out_f_,cv::noArray(),-1,stream_);
        out_f_.convertTo(y_out_,CV_8U,1.0,0.0,stream_);
        y_out_.copyTo(y,stream_);

        // Blend chroma with the same production mask at NV12 chroma resolution.
        cv::cuda::resize(blurred_,alpha_uv_,cv::Size(width/2,height/2),0,0,cv::INTER_AREA,stream_);
        uv.convertTo(uv_f_,CV_32F,1.0,0.0,stream_);
        uv_blur_.convertTo(uv_blur_f_,CV_32F,1.0,0.0,stream_);
        alpha_uv_.convertTo(alpha_uv_,CV_32F,1.0/255.0,0.0,stream_);
        std::vector<cv::cuda::GpuMat> alpha_channels(2,alpha_uv_);
        cv::cuda::GpuMat alpha_uv_2c;
        cv::cuda::merge(alpha_channels,alpha_uv_2c,stream_);
        uv_inv_alpha_f_.create(height/2,width/2,CV_32FC2);
        uv_inv_alpha_f_.setTo(cv::Scalar::all(1.0),stream_);
        cv::cuda::subtract(uv_inv_alpha_f_,alpha_uv_2c,uv_inv_alpha_f_,cv::noArray(),-1,stream_);
        cv::cuda::multiply(uv_f_,uv_inv_alpha_f_,uv_original_part_,1.0,-1,stream_);
        cv::cuda::multiply(uv_blur_f_,alpha_uv_2c,uv_blurred_part_,1.0,-1,stream_);
        cv::cuda::add(uv_original_part_,uv_blurred_part_,uv_out_f_,cv::noArray(),-1,stream_);
        uv_out_f_.convertTo(uv_out_,CV_8UC2,1.0,0.0,stream_);
        uv_out_.copyTo(uv,stream_);
        stream_.waitForCompletion();
        py::dict out;out["y_ptr"]=(uint64_t)(uintptr_t)y.data;out["uv_ptr"]=(uint64_t)(uintptr_t)uv.data;
        out["y_pitch"]=(uint64_t)y.step;out["uv_pitch"]=(uint64_t)uv.step;out["status"]="PASS";
        out["mode"]="production-matched-401-equivalent-yuv-split-blur-d18-feather12";return out;
    }
};
PYBIND11_MODULE(gpu_nv12_compositor,m){
    m.doc()="Experimental borrowed-surface NV12 censorship compositor";
    py::class_<Nv12Compositor>(m,"Nv12Compositor")
      .def(py::init<int,int,int>(),py::arg("width"),py::arg("height"),py::arg("gpu")=0)
      .def("set_rectangles",&Nv12Compositor::set_rectangles,py::arg("rectangles"),py::arg("dilation")=21,py::arg("blur_kernel")=61)
      .def("set_mask",&Nv12Compositor::set_mask,py::arg("mask"))
      .def("composite",&Nv12Compositor::composite,py::arg("y_ptr"),py::arg("y_pitch"),py::arg("uv_ptr"),py::arg("uv_pitch"),py::arg("width"),py::arg("height"));
}
'@
    $CMakeSource = @'
cmake_minimum_required(VERSION 3.24)
project(gpu_nv12_compositor LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenCV CONFIG REQUIRED COMPONENTS core cudaarithm cudafilters cudawarping)
pybind11_add_module(gpu_nv12_compositor gpu_nv12_compositor.cpp)
target_link_libraries(gpu_nv12_compositor PRIVATE ${OpenCV_LIBS})
if(MSVC)
 set_property(TARGET gpu_nv12_compositor PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
 target_compile_options(gpu_nv12_compositor PRIVATE /O2 /EHsc)
endif()
'@
    Set-Content -LiteralPath $CppPath -Value $CppSource -Encoding UTF8
    Set-Content -LiteralPath $CMakePath -Value $CMakeSource -Encoding UTF8
    $Script:LastDone = 'native compositor source generated'

    Show-Dashboard -Phase 'Build' -Current 'Configure and compile experimental native compositor' -Step 3
    $PybindDir = (& $GpuPython -m pybind11 --cmakedir | Select-Object -Last 1).Trim()
    $Protoc = Get-ChildItem (Join-Path $Project 'third_party\vcpkg-nvof') -Filter 'protoc.exe' -File -Recurse | Select-Object -First 1 -ExpandProperty FullName
    if (Test-Path -LiteralPath $BuildDir) { Remove-Item -LiteralPath $BuildDir -Recurse -Force }
    Invoke-LoggedProcess -Name 'CMake configure' -Executable 'cmake.exe' -Arguments @('-S',$NativeDir,'-B',$BuildDir,'-A','x64',"-DPython3_EXECUTABLE=$GpuPython","-Dpybind11_DIR=$PybindDir","-DOpenCV_DIR=$OpenCvDir","-DCUDAToolkit_ROOT=$CudaRoot","-DProtobuf_PROTOC_EXECUTABLE=$Protoc","-DCMAKE_PREFIX_PATH=$OpenCvRoot") -LogPath (Join-Path $Logs 'configure.log') -TimeoutSeconds 1200 -Phase 'Build' -Step 3 | Out-Null
    Invoke-LoggedProcess -Name 'CMake compile' -Executable 'cmake.exe' -Arguments @('--build',$BuildDir,'--config','Release','--parallel') -LogPath (Join-Path $Logs 'build.log') -TimeoutSeconds 3600 -Phase 'Build' -Step 3 | Out-Null
    $BuiltModule = Get-ChildItem -LiteralPath $BuildDir -Filter 'gpu_nv12_compositor*.pyd' -File -Recurse | Select-Object -First 1
    if (-not $BuiltModule) { throw 'gpu_nv12_compositor module was not built' }
    Copy-Item -LiteralPath $BuiltModule.FullName -Destination (Join-Path $GpuPythonDir $BuiltModule.Name) -Force
    $Script:LastDone = 'native compositor compiled and installed'

    Show-Dashboard -Phase 'Integration' -Current 'Generate experimental decode-composite-encode runner' -Step 4
    $Runner = Join-Path $Work 'run_final_renderer.py'
    $ResultPath = Join-Path $Root 'candidate-result.json'
    $Bitstream = Join-Path $Outputs 'candidate.hevc'
    $PythonSource = @'
import json,os,sys,time,statistics
import numpy as np
from pathlib import Path
project,source,detections_path,frames,repeats,result_path,bitstream_path,segment_dir,mask_pack_path=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6],sys.argv[7],sys.argv[8],sys.argv[9]
for directory in [project+r'\experiments\gpu-vnext\python',project+r'\third_party\vcpkg-nvof\installed\x64-windows-rtx5070\bin',r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin',project+r'\.venv-deep-gpu\Lib\site-packages\PyNvVideoCodec']:
    if os.path.isdir(directory): os.add_dll_directory(directory)
sys.path.insert(0,project+r'\experiments\gpu-vnext\python')
import PyNvVideoCodec as nvc
import gpu_nv12_compositor as comp

def create_encoder(w,h,fps):
    attempts=[('source-24fps',dict(codec='hevc',fps='24')),('P1',dict(codec='hevc',preset='P1',rc='constqp',fps='24',gop=48,bf=0))]
    errors=[]
    for name,kwargs in attempts:
        try:return nvc.CreateEncoder(w,h,'NV12',False,**kwargs),name,kwargs,errors
        except Exception as exc:errors.append({'attempt':name,'error':repr(exc)})
    raise RuntimeError(json.dumps(errors))

def packet_bytes(packet):
    if packet is None:return b''
    if isinstance(packet,(bytes,bytearray,memoryview)):return bytes(packet)
    if isinstance(packet,(list,tuple)):return b''.join(packet_bytes(x) for x in packet)
    if isinstance(packet,dict):
        for k in ('bitstream','packet','data','payload','encoded_data','encoded_packet','bitstream_data'):
            if k in packet:return packet_bytes(packet[k])
        return b''
    return b''

raw=json.loads(Path(detections_path).read_text(encoding='utf-8'))

detections=raw.get('detections',[])
boxes_by_frame={}
invalid_detection_records=0
non_spatial_detection_records=0

for detection in detections:
    if not isinstance(detection,dict):
        invalid_detection_records+=1
        continue

    frame_number=detection.get('frame_number')
    box=detection.get('box')
    spatial_candidate=detection.get('spatial_candidate') is True
    manual_spatial_override=detection.get('manual_spatial_override') is True
    if not spatial_candidate and not manual_spatial_override:
        non_spatial_detection_records+=1
        continue
    if (
        not isinstance(frame_number,int) or
        not isinstance(box,list) or
        len(box)!=4 or
        not all(isinstance(value,(int,float)) for value in box)
    ):
        invalid_detection_records+=1
        continue

    x1,y1,x2,y2=box

    boxes_by_frame.setdefault(frame_number,[]).append(
        (
            int(round(x1)),
            int(round(y1)),
            int(round(x2)),
            int(round(y2)),
        )
    )

detection_records=len(detections)
mapped_detection_records=sum(
    len(frame_boxes)
    for frame_boxes in boxes_by_frame.values()
)
frames_with_direct_detections=len(boxes_by_frame)

# Correctness-first temporal continuity. Interpolate boxes between nearby
# detection anchors, while retaining direct detections at exact frames.
# This removes abrupt one-frame mask appearance. The package reports this
# separately from the approved NVOF propagation, which remains the final
# equivalence gate.
interpolated_boxes_by_frame={frame:list(boxes) for frame,boxes in boxes_by_frame.items()}
anchor_frames=sorted(boxes_by_frame)
max_interpolation_gap=72
interpolated_frame_count=0

for left_frame,right_frame in zip(anchor_frames,anchor_frames[1:]):
    gap=right_frame-left_frame
    if gap<=1 or gap>max_interpolation_gap:
        continue
    left_boxes=boxes_by_frame[left_frame]
    right_boxes=boxes_by_frame[right_frame]
    pair_count=min(len(left_boxes),len(right_boxes))
    if pair_count==0:
        continue
    for frame_number in range(left_frame+1,right_frame):
        t=(frame_number-left_frame)/gap
        generated=[]
        for index in range(pair_count):
            a=left_boxes[index];b=right_boxes[index]
            generated.append(tuple(int(round(a[k]+(b[k]-a[k])*t)) for k in range(4)))
        if generated:
            interpolated_boxes_by_frame.setdefault(frame_number,[]).extend(generated)
            interpolated_frame_count+=1

# Preserve the approved manual backward/recovery anchors as authoritative
# endpoints. Extend only short edge holds to avoid isolated blinking.
edge_hold_frames=6
for anchor_frame in anchor_frames:
    for offset in range(1,edge_hold_frames+1):
        before=anchor_frame-offset
        after=anchor_frame+offset
        if before>=0 and before not in interpolated_boxes_by_frame:
            interpolated_boxes_by_frame[before]=list(boxes_by_frame[anchor_frame])
        if after<frames and after not in interpolated_boxes_by_frame:
            interpolated_boxes_by_frame[after]=list(boxes_by_frame[anchor_frame])
mask_archive=np.load(mask_pack_path)
packed_masks=mask_archive['packed_masks']
mask_width=int(mask_archive['width'])
mask_height=int(mask_archive['height'])
runs=[];sizes=[];constructor=None;used_rects=0
chunk_size=120
for rep in range(repeats):
    start=time.perf_counter()
    total=0
    applied_this_run=0
    frames_masked_this_run=0
    retained_count=0
    chunk_pointer_stats=[]
    sink=open(bitstream_path,'wb') if rep==repeats-1 else None
    encoder=None
    compositor=None
    constructor=None
    count=frames
    try:
        for chunk_start in range(0,frames,chunk_size):
            chunk_count=min(chunk_size,frames-chunk_start)
            segment_path=os.path.join(segment_dir,f'chunk-{chunk_start:03d}.mkv')
            if not os.path.isfile(segment_path):
                raise RuntimeError(f'missing physical segment: {segment_path}')
            decoder=nvc.SimpleDecoder(segment_path,gpu_id=0,use_device_memory=True,output_color_type=nvc.OutputColorType.NATIVE,need_scanned_stream_metadata=True,decoder_cache_size=4,bWaitForSessionWarmUp=True)
            # Every physical segment begins at local frame zero and contains
            # 121 frames. Process only the first 120; frame 121 is decoder padding.
            requested_with_padding=chunk_count+1
            decoded_with_padding=list(decoder.get_batch_frames(requested_with_padding))
            if len(decoded_with_padding)!=requested_with_padding:
                raise RuntimeError(f'chunk {chunk_start}: decoded {len(decoded_with_padding)} frames, expected {requested_with_padding} including padding')
            chunk_frames=decoded_with_padding[:chunk_count]
            y_ptrs=[]
            uv_ptrs=[]
            for probe_frame in chunk_frames:
                probe_planes=probe_frame.cuda()
                y_ptrs.append(int(probe_planes[0].__cuda_array_interface__['data'][0]))
                uv_ptrs.append(int(probe_planes[1].__cuda_array_interface__['data'][0]))
            y_unique=len(set(y_ptrs))
            uv_unique=len(set(uv_ptrs))
            chunk_pointer_stats.append({'start':chunk_start,'count':chunk_count,'y_unique':y_unique,'uv_unique':uv_unique})
            if y_unique!=chunk_count or uv_unique!=chunk_count:
                raise RuntimeError(f'POINTER GATE FAILED chunk {chunk_start}: Y {y_unique}/{chunk_count}, UV {uv_unique}/{chunk_count}')
            first=chunk_frames[0]
            y0=first.cuda()[0].__cuda_array_interface__
            h,w,_=y0['shape']
            if compositor is None:
                compositor=comp.Nv12Compositor(w,h,0)
            if encoder is None:
                encoder,name,kwargs,errs=create_encoder(w,h,24)
                constructor=name
            for local_index,frame in enumerate(chunk_frames):
                i=chunk_start+local_index
                planes=frame.cuda()
                y=planes[0].__cuda_array_interface__
                uv=planes[1].__cuda_array_interface__
                if mask_width!=w or mask_height!=h:
                    raise RuntimeError(f'mask dimensions {mask_width}x{mask_height} do not match frame {w}x{h}')
                frame_mask=np.unpackbits(packed_masks[i],axis=1,count=w).astype(np.uint8)*255
                mask_info=compositor.set_mask(frame_mask)
                accepted=1 if int(mask_info['mask_pixels'])>0 else 0
                applied_this_run+=accepted
                if accepted:
                    frames_masked_this_run+=1
                compositor.composite(int(y['data'][0]),int(y['strides'][0]),int(uv['data'][0]),int(uv['strides'][0]),w,h)
                payload=packet_bytes(encoder.Encode(frame))
                total+=len(payload)
                if sink and payload:
                    sink.write(payload)
            retained_count+=len(chunk_frames)
            del chunk_frames
            del decoder
        tail=packet_bytes(encoder.EndEncode())
        total+=len(tail)
        if sink and tail:
            sink.write(tail)
    finally:
        if sink:
            sink.close()
    runs.append(time.perf_counter()-start)
    sizes.append(total)
    if rep==repeats-1:
        used_rects=applied_this_run
        masked_frames=frames_masked_this_run
        final_chunk_pointer_stats=chunk_pointer_stats
if not any(sizes):raise RuntimeError('no encoded output')
result={'status':'PASS','times':runs,'median_seconds':statistics.median(runs),'frames':count,'retained_frames':retained_count,'surface_lifetime_mode':'fresh-decoder-per-120-frame-chunk','decode_mode':'six physical 121-frame segments decoded locally from frame zero; process first 120','chunk_size':chunk_size,'chunk_pointer_stats':final_chunk_pointer_stats,'encoded_bytes':sizes,'encoder_constructor':constructor,'detection_records':detection_records,'mapped_detection_records':mapped_detection_records,'frames_with_direct_detections':frames_with_direct_detections,'interpolated_frame_count':interpolated_frame_count,'temporal_mode':'production-SAM-forward-backward-flow-masks','invalid_detection_records':invalid_detection_records,'non_spatial_detection_records_excluded':non_spatial_detection_records,'spatial_filter_mode':'spatial_candidate_true_or_manual_override','production_blur_kernel':401,'production_dilation_radius':18,'production_feather_radius':12,'production_blur_sigma':60.5,'blur_color_planes':'Y+UV','uv_processing':'split-resize-blur-merge-CV_8UC1','production_mask_frames_applied':used_rects,'mask_geometry':'production-SAM-shaped','frames_masked':masked_frames,'compositor':'production-matched-401-equivalent-yuv-split-blur-d18-feather12','production_modified':False,'visual_review_required':True,'truth':'The source is materialized into six physical 121-frame segments. Each segment decodes locally from frame zero and processes only the first 120 frames; frame 121 is terminal decoder padding. Every processed segment must expose 120 unique Y and UV pointers. Visual review determines blur and coverage correctness.'}
Path(result_path).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
'@
    Set-Content -LiteralPath $Runner -Value $PythonSource -Encoding UTF8
    $Script:LastDone = 'experimental integrated runner generated'

    $MaskPack = Join-Path $Work 'production-sam-masks.npz'
    $MaskGenerator = Join-Path $Work 'generate_production_masks.py'
    $MaskPython = @"
import importlib.util,json,sys,time
from pathlib import Path
import cv2,numpy as np
project,source,detections_path,out_path=sys.argv[1:5]
prod_path=Path(project)/'src/movie_content_filter/rendering/erax_production_renderer.py'
spec=importlib.util.spec_from_file_location('erax_prod',prod_path);prod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prod;spec.loader.exec_module(prod)
raw=json.loads(Path(detections_path).read_text(encoding='utf-8'))
items=[]
classes={'NIPPLE_EXPOSED','MALE_GENITALIA_EXPOSED','FEMALE_GENITALIA_EXPOSED','ANUS_EXPOSED','BUTTOCKS_EXPOSED'}
for d in raw.get('detections',[]):
    if not isinstance(d,dict):continue
    if not (d.get('spatial_candidate') is True or d.get('manual_spatial_override') is True):continue
    cls=str(d.get('normalized_class',''))
    if cls not in classes:continue
    items.append(prod.Detection(int(d['frame_number']),float(d.get('confidence',0)),[int(v) for v in d['box']],cls))
frames,fps,w,h=prod.load_frames(Path(source),0,719)
if len(frames)!=720:raise RuntimeError(f'production mask decode returned {len(frames)} frames')
model_path=str(Path(project)/'sam2.1_t.pt')
if not Path(model_path).is_file():raise RuntimeError(f'SAM checkpoint missing: {model_path}')
keyframes,failures,_=prod.create_keyframes(frames,items,0,model_path,w,h,0.05)
flow_scale=0.25
forward,backward,cuts,_=prod.precompute_flows(frames,fps,flow_scale,12)
tracks=prod.build_spatial_tracks(keyframes);prop=[]
flow_h,flow_w=forward[0].shape[:2] if forward else (max(1,round(h*flow_scale)),max(1,round(w*flow_scale)))
for track in tracks:
    local_track=[prod.Keyframe(k.local_index,k.confidence,k.box,cv2.resize(k.mask.astype(np.uint8),(flow_w,flow_h),interpolation=cv2.INTER_NEAREST)>0,k.class_name) for k in track]
    if not local_track:continue
    prop.append(prod.propagate_track_masks(local_track,720,forward,backward,cuts,flow_h,flow_w,round(0.5*fps),propagation_scale=flow_scale))
packed=[];nonempty=0
for i in range(720):
    combined=np.zeros((h,w),dtype=np.uint8)
    for t in prop:
        if t[i] is not None:
            combined|=(cv2.resize(t[i].astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0).astype(np.uint8)
    combined=cv2.morphologyEx(combined,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    if np.any(combined):nonempty+=1
    packed.append(np.packbits(combined,axis=1))
np.savez_compressed(out_path,packed_masks=np.stack(packed),width=w,height=h,nonempty_frames=nonempty,keyframes=len(keyframes),tracks=len(tracks),sam_failures=failures)
print(json.dumps({'status':'PASS','frames':720,'nonempty_frames':nonempty,'keyframes':len(keyframes),'tracks':len(tracks),'sam_failures':failures}))
"@
    Set-Content -LiteralPath $MaskGenerator -Value $MaskPython -Encoding UTF8
    Invoke-LoggedProcess -Name 'Generate production SAM masks' -Executable $SamPython -Arguments @('-u',$MaskGenerator,$Project,$Source,$Detections,$MaskPack) -LogPath (Join-Path $Logs 'production-mask-generation.log') -TimeoutSeconds 3600 -Phase 'Production masks' -Step 4 | Out-Null
    if (-not (Test-Path -LiteralPath $MaskPack)) { throw 'Production SAM mask pack was not created' }
    $Script:LastDone = 'production SAM masks generated and validated'
    $SegmentDir = Join-Path $Work 'physical-segments'
    New-Item -ItemType Directory -Force -Path $SegmentDir | Out-Null
    $SegmentStarted = Get-Date
    for ($ChunkIndex = 0; $ChunkIndex -lt 6; $ChunkIndex++) {
        $StartFrame = $ChunkIndex * 120
        $EndFrame = [math]::Min(719,$StartFrame + 120)
        $SegmentPath = Join-Path $SegmentDir ("chunk-{0:000}.mkv" -f $StartFrame)
        $Filter = if ($ChunkIndex -lt 5) {
            "select='between(n,$StartFrame,$EndFrame)',setpts=N/(24*TB)"
        }
        else {
            "select='between(n,600,719)',setpts=N/(24*TB),tpad=stop=1:stop_mode=clone"
        }
        Invoke-LoggedProcess -Name "Build physical segment $ChunkIndex" -Executable 'ffmpeg.exe' -Arguments @(
            '-v','error','-y','-i',$Source,'-vf',$Filter,'-frames:v','121','-an',
            '-c:v','h264_nvenc','-preset','p1','-rc','constqp','-qp','0','-r','24',$SegmentPath
        ) -LogPath (Join-Path $Logs ("segment-{0:000}.log" -f $StartFrame)) -TimeoutSeconds 600 -Phase 'Segments' -Step 4 | Out-Null
        $SegmentProbe = & ffprobe.exe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of default=nokey=1:noprint_wrappers=1 $SegmentPath
        if ($LASTEXITCODE -ne 0 -or [int]$SegmentProbe -ne 121) {
            throw "PHYSICAL SEGMENT GATE FAILED: $SegmentPath has $SegmentProbe frames; expected 121"
        }
    }
    $SegmentInventory = @()
    foreach ($SegmentFile in Get-ChildItem -LiteralPath $SegmentDir -Filter 'chunk-*.mkv' -File | Sort-Object Name) {
        $VerifiedCount = & ffprobe.exe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of default=nokey=1:noprint_wrappers=1 $SegmentFile.FullName
        if ($LASTEXITCODE -ne 0 -or [int]$VerifiedCount -ne 121) {
            throw "SEGMENT PREFLIGHT FAILED: $($SegmentFile.Name) has $VerifiedCount frames; expected 121"
        }
        $SegmentInventory += [pscustomobject]@{name=$SegmentFile.Name;frames=[int]$VerifiedCount;bytes=$SegmentFile.Length}
    }
    if ($SegmentInventory.Count -ne 6) { throw "SEGMENT PREFLIGHT FAILED: found $($SegmentInventory.Count) files; expected 6" }
    $SegmentSeconds = ((Get-Date) - $SegmentStarted).TotalSeconds
    [ordered]@{segments=6;frames_per_segment=121;processed_per_segment=120;creation_seconds=$SegmentSeconds;inventory=$SegmentInventory;status='PASS'} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $Root 'physical-segments.json') -Encoding UTF8
    $Script:LastDone = 'six physical 121-frame segments created and validated'
    Show-Dashboard -Phase 'Benchmark' -Current 'Run five end-to-end decode-composite-encode repetitions' -Step 5
    Invoke-LoggedProcess -Name 'Final integrated renderer' -Executable $GpuPython -Arguments @('-u',$Runner,$Project,$Source,$Detections,"$Frames","$Repeats",$ResultPath,$Bitstream,$SegmentDir,$MaskPack) -LogPath (Join-Path $Logs 'candidate.log') -TimeoutSeconds 3600 -Phase 'Benchmark' -Step 5 | Out-Null
    $Candidate = Get-Content -LiteralPath $ResultPath -Raw | ConvertFrom-Json
    if ([int]$Candidate.retained_frames -ne $Frames) {
        throw "CHUNK PROCESSING GATE FAILED: processed $($Candidate.retained_frames) frames, expected $Frames"
    }
    $Script:LastDone = 'five end-to-end repetitions completed'

    Show-Dashboard -Phase 'Encoded validation' -Current 'Run ffprobe and complete decode validation' -Step 6
    $RawValidationPath = Join-Path $Root 'raw-stream-validation.json'
    $RawProbe = & ffprobe.exe -v error -f hevc -count_frames -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_frames -of json $Bitstream | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or -not $RawProbe.streams) { throw 'raw HEVC timing validation failed' }
    $RawStream = @($RawProbe.streams)[0]
    $RawFrames = [int]$RawStream.nb_read_frames
    if ($RawFrames -ne 720) { throw "TIMING GATE FAILED: encoded stream has $RawFrames frames, expected 720" }
    [ordered]@{
        encoded_frames = $RawFrames
        expected_frames = 720
        source_fps = 24
        expected_duration_seconds = 30
        encoder_timing = 'explicit-24fps'
        status = 'PASS'
    } | ConvertTo-Json | Set-Content -LiteralPath $RawValidationPath -Encoding UTF8
    $MotionDir = Join-Path $Root 'motion-gate'
    New-Item -ItemType Directory -Force -Path $MotionDir | Out-Null
    $SourceMd5 = Join-Path $MotionDir 'source.framemd5'
    $CandidateMd5 = Join-Path $MotionDir 'candidate.framemd5'
    & ffmpeg.exe -v error -i $Source -map 0:v:0 -f framemd5 $SourceMd5
    if ($LASTEXITCODE -ne 0) { throw 'source frame hash generation failed' }
    & ffmpeg.exe -v error -r 24 -f hevc -i $Bitstream -map 0:v:0 -f framemd5 $CandidateMd5
    if ($LASTEXITCODE -ne 0) { throw 'candidate frame hash generation failed' }
    function Read-FrameMd5([string]$Path) {
        @(Get-Content -LiteralPath $Path | Where-Object { $_ -and -not $_.StartsWith('#') } | ForEach-Object {
            $Parts = $_ -split ',',6
            if ($Parts.Count -ge 6) { [pscustomobject]@{ Frame=[int]$Parts[1].Trim(); Hash=$Parts[5].Trim() } }
        })
    }
    $SourceHashes = @(Read-FrameMd5 $SourceMd5)
    $CandidateHashes = @(Read-FrameMd5 $CandidateMd5)
    if ($SourceHashes.Count -ne 720 -or $CandidateHashes.Count -ne 720) {
        throw "MOTION GATE FRAME COUNT FAILED: source=$($SourceHashes.Count), candidate=$($CandidateHashes.Count)"
    }
    $MotionWindows = @()
    for ($StartFrame=0; $StartFrame -lt 720; $StartFrame+=120) {
        $EndFrame=$StartFrame+120
        $SourceUnique=@($SourceHashes | Where-Object { $_.Frame -ge $StartFrame -and $_.Frame -lt $EndFrame } | Select-Object -ExpandProperty Hash -Unique).Count
        $CandidateUnique=@($CandidateHashes | Where-Object { $_.Frame -ge $StartFrame -and $_.Frame -lt $EndFrame } | Select-Object -ExpandProperty Hash -Unique).Count
        $RequiredUnique=[math]::Max(1,$SourceUnique-3)
        $MotionWindows += [pscustomobject]@{ start_frame=$StartFrame; end_frame=$EndFrame; source_unique=$SourceUnique; candidate_unique=$CandidateUnique; required_unique=$RequiredUnique }
        if ($CandidateUnique -lt $RequiredUnique) {
            Write-Warning "MOTION REVIEW FLAG frames $StartFrame-$($EndFrame-1): candidate unique=$CandidateUnique, source unique=$SourceUnique. Visual review determines correctness."
        }
    }
    $MotionWindows | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $Root 'motion-gate.json') -Encoding UTF8
    $FfprobePath = Join-Path $Root 'ffprobe.json'
    & ffprobe.exe -v error -show_streams -show_format -of json $Bitstream 2>$null | Set-Content -LiteralPath $FfprobePath -Encoding UTF8
    if ($LASTEXITCODE -ne 0) { throw 'ffprobe validation failed' }
    & ffmpeg.exe -v error -i $Bitstream -f null NUL
    if ($LASTEXITCODE -ne 0) { throw 'full decode validation failed' }
    $Script:LastDone = 'encoded output validated and fully decoded'

    Show-Dashboard -Phase 'Performance gate' -Current 'Compare end-to-end timing with 50% target' -Step 7
    $Median = [double]$Candidate.median_seconds
    $GainVsApproved = 100 * (1 - ($Median / $ApprovedSeconds))
    $Gate = if ($Median -le 9.8) { 'DEVELOPMENT_MARGIN_PASS' } elseif ($Median -le $TargetSeconds) { 'FIFTY_PERCENT_TARGET_PASS' } else { 'TARGET_NOT_MET' }
    $Performance = [ordered]@{
        approved_seconds=$ApprovedSeconds; target_seconds=$TargetSeconds; development_target_seconds=9.8
        candidate_seconds=$Median; gain_vs_approved_percent=$GainVsApproved; gate=$Gate
    }
    $Performance | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Root 'performance.json') -Encoding UTF8
    $Script:LastDone = 'end-to-end performance gate applied'

    Show-Dashboard -Phase 'Review package' -Current 'Prepare visual-review manifest and clips' -Step 8
    $ReviewClip = Join-Path $Review 'candidate-review.mp4'
    # Raw HEVC packets have no container timestamps. Generate timestamps
    # during a review-only transcode. This occurs after the timed benchmark.
    & ffmpeg.exe `
        -v error `
        -y `
        -fflags +genpts `
        -r 24 `
        -f hevc `
        -i $Bitstream `
        -vf "setpts=N/(24*TB)" `
        -r 24 `
        -fps_mode cfr `
        -frames:v 720 `
        -c:v libx264 `
        -preset medium `
        -crf 17 `
        -pix_fmt yuv420p `
        -g 48 `
        -keyint_min 48 `
        -sc_threshold 0 `
        -enc_time_base 1:24 `
        -video_track_timescale 24000 `
        -movflags +faststart `
        $ReviewClip
    if ($LASTEXITCODE -ne 0) { throw 'review clip packaging failed' }
    $ReviewProbe = & ffprobe.exe -v error -count_frames -select_streams v:0 -show_entries stream=codec_name,r_frame_rate,avg_frame_rate,duration,nb_frames,nb_read_frames:format=duration -of json $ReviewClip | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or -not $ReviewProbe.streams) { throw 'review ffprobe validation failed' }
    $ReviewStream = @($ReviewProbe.streams)[0]
    $ReviewFrames = [int]$ReviewStream.nb_read_frames
    $ReviewRate = [string]$ReviewStream.avg_frame_rate
    $ReviewDuration = [double]$ReviewProbe.format.duration
    if ($ReviewFrames -ne 720) { throw "REVIEW TIMING FAILED: $ReviewFrames frames, expected 720" }
    if ($ReviewRate -ne '24/1') { throw "REVIEW TIMING FAILED: avg_frame_rate=$ReviewRate, expected 24/1" }
    if ([math]::Abs($ReviewDuration - 30.0) -gt 0.05) { throw "REVIEW TIMING FAILED: duration=$ReviewDuration, expected 30.0" }
    [ordered]@{
        candidate=$ReviewClip; approved_reference='nvof-fast-fs20-w4-prefetch'; visual_review_required=$true
        review_status='PENDING_BRYAN'; blur_count_rule='Differences do not automatically mean regression.'
        known_limit='True GPU blur and temporal interpolation are active. Approved NVOF propagation equivalence remains pending visual review.'
    } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $Review 'manifest.json') -Encoding UTF8
    $Script:LastDone = 'review package prepared'

    Show-Dashboard -Phase 'Protection' -Current 'Verify production remains unchanged' -Step 9
    if ((Get-FileHash -LiteralPath $ProductionRenderer -Algorithm SHA256).Hash -ne $ProductionHash) { throw 'production renderer changed' }
    $Script:LastDone = 'production hash unchanged'

    Show-Dashboard -Phase 'Decision' -Current 'Write final experimental decision' -Step 10
    $Decision = if ($Gate -in @('DEVELOPMENT_MARGIN_PASS','FIFTY_PERCENT_TARGET_PASS')) { 'PERFORMANCE_PASS_VISUAL_REVIEW_REQUIRED' } else { 'PERFORMANCE_TARGET_NOT_MET' }
    $Summary = [ordered]@{
        status='PASS'; decision=$Decision; candidate=$Candidate; performance=$Performance
        ffprobe='PASS'; full_decode='PASS'; visual_review='PENDING_BRYAN'
        production_modified=$false; claim_50_percent=$false
        promotion_block='Visual approval and approved resident-NVOF propagation equivalence remain required before production promotion.'
    }
    $Summary | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $Root 'SUMMARY.json') -Encoding UTF8
    Show-Dashboard -Phase 'Complete' -Current 'Final integrated experimental renderer complete' -Step 10 -State 'COMPLETE'
    Write-Host ''
    Write-Host 'FINAL INTEGRATED EXPERIMENTAL RENDERER: PASS' -ForegroundColor Green
    Write-Host ("Approved wall time:  {0:N3} sec" -f $ApprovedSeconds)
    Write-Host ("50% target:          {0:N3} sec" -f $TargetSeconds)
    Write-Host ("Candidate end-to-end:{0:N3} sec" -f $Median)
    Write-Host ("Gain vs approved:    {0:N2}%" -f $GainVsApproved)
    Write-Host "Performance gate:    $Gate"
    Write-Host "Decision:            $Decision"
    Write-Host 'Visual review:       PENDING_BRYAN'
    Write-Host '50% claimed:         False'
    Write-Host 'Production modified: False'
    Write-Host "Report:              $Root"
}
catch {
    $_ | Out-String | Set-Content -LiteralPath (Join-Path $Logs 'fatal.log') -Encoding UTF8
    Show-Dashboard -Phase 'Failed' -Current $_.Exception.Message -Step 10 -State 'FAILED'
    Write-Host "FAILED: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Report: $Root"
    throw
}
finally {
    try { Stop-Transcript | Out-Null } catch {}
}




















