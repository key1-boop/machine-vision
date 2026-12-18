#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <filesystem>
#include <windows.h>

using namespace cv;
using namespace std;

// ============================================================
// 练习 1（方法一）：遍历所有像素实现 Gamma 矫正
// 1. 像素值归一化到 [0, 1]
// 2. Output = Input ^ gamma
// 3. Intensity = Output * 255
// 支持单通道 (CV_8UC1) 和三通道 (CV_8UC3) 图像
// ============================================================
void gammaCorrectionPixel(const Mat& srcMat, Mat& dstMat, double gamma)
{
    CV_Assert(srcMat.depth() == CV_8U);
    dstMat.create(srcMat.size(), srcMat.type());

    int rows = srcMat.rows;
    int cols = srcMat.cols;
    int channels = srcMat.channels();

    for (int r = 0; r < rows; ++r)
    {
        const uchar* srcPtr = srcMat.ptr<uchar>(r);
        uchar* dstPtr = dstMat.ptr<uchar>(r);
        for (int c = 0; c < cols * channels; ++c)
        {
            double normalized = srcPtr[c] / 255.0;          // 1. 归一化到 [0, 1]
            double output = pow(normalized, gamma);         // 2. Output = Input^gamma
            dstPtr[c] = saturate_cast<uchar>(output * 255.0 + 0.5); // 3. 映射回 [0, 255]
        }
    }
}

// ============================================================
// 练习 1（方法二）：查表法 (LUT) 实现 Gamma 矫正
// 建立长度为 256 的查询表数组 Lut[256]：
//   对 i ∈ [0, 255]：
//     1. 下标值归一化到 [0, 1]
//     2. Output = Input ^ gamma
//     3. Lut[i] = Output * 255
// 再遍历图像所有像素，以像素值为下标直接查表
// ============================================================
void gammaCorrectionLUT(const Mat& srcMat, Mat& dstMat, double gamma)
{
    CV_Assert(srcMat.depth() == CV_8U);

    // 建立查询表 Lut，size == 256
    uchar Lut[256];
    for (int i = 0; i < 256; ++i)
    {
        double normalized = i / 255.0;                      // 1. 归一化到 [0, 1]
        double output = pow(normalized, gamma);             // 2. Output = Input^gamma
        Lut[i] = saturate_cast<uchar>(output * 255.0 + 0.5);// 3. Lut[i] = Output * 255
    }

    dstMat.create(srcMat.size(), srcMat.type());
    int rows = srcMat.rows;
    int cols = srcMat.cols;
    int channels = srcMat.channels();

    // 遍历所有像素，直接从 Lut 中读出变换后的像素值
    for (int r = 0; r < rows; ++r)
    {
        const uchar* srcPtr = srcMat.ptr<uchar>(r);
        uchar* dstPtr = dstMat.ptr<uchar>(r);
        for (int c = 0; c < cols * channels; ++c)
        {
            dstPtr[c] = Lut[srcPtr[c]];
        }
    }
}

// ============================================================
// 练习 2：对 3 通道图像进行直方图均衡化
// OpenCV 原函数 equalizeHist 只支持 8 位单通道图像，
// 这里将 3 通道图像拆分 (split) 为 B/G/R 三个单通道，
// 分别调用 equalizeHist 后再合并 (merge)
// ============================================================
void equalizeHistColor(const Mat& srcMat, Mat& dstMat)
{
    CV_Assert(!srcMat.empty() && srcMat.depth() == CV_8U);

    if (srcMat.channels() == 1)
    {
        equalizeHist(srcMat, dstMat);
        return;
    }

    vector<Mat> channels;
    split(srcMat, channels);
    for (size_t i = 0; i < channels.size(); ++i)
    {
        equalizeHist(channels[i], channels[i]);
    }
    merge(channels, dstMat);
}

// 交互式调节练习 3 Gamma 值的回调函数与上下文
struct GammaCallbackData
{
    Mat src;
    string winName;
};

void onGammaTrackbar(int pos, void* userdata)
{
    auto* data = static_cast<GammaCallbackData*>(userdata);
    // 滑动条范围 [1, 300] 映射到 gamma ∈ [0.01, 3.00]
    double gamma = max(pos, 1) / 100.0;

    Mat dst;
    gammaCorrectionLUT(data->src, dst, gamma);

    // 在左上角标注当前 gamma 值
    string label = cv::format("gamma = %.2f", gamma);
    putText(dst, label, Point(20, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 2);
    imshow(data->winName, dst);
}

// 自动查找测试图片路径（兼容 VS 直接运行、exe 目录运行或命令行指定路径）
string resolveImagePath(const string& preferredPath)
{
    vector<string> candidates;
    if (!preferredPath.empty())
        candidates.push_back(preferredPath);
    candidates.push_back("gtest.jpg");
    candidates.push_back("..\\..\\hello_opencv\\gtest.jpg");
    candidates.push_back("E:\\vs2026project\\class_11\\hello_opencv\\gtest.jpg");

    for (const auto& path : candidates)
    {
        if (filesystem::exists(path))
            return path;
    }
    return preferredPath.empty() ? "gtest.jpg" : preferredPath;
}

int main(int argc, char** argv)
{
    // 工程启用了 /utf-8 编译选项，控制台切换到 UTF-8 避免中文乱码
    SetConsoleOutputCP(CP_UTF8);

    bool noGui = false;
    string customPath;
    for (int i = 1; i < argc; ++i)
    {
        string arg = argv[i];
        if (arg == "--no-gui")
            noGui = true;
        else
            customPath = arg;
    }

    string imgPath = resolveImagePath(customPath);
    Mat srcMat = imread(imgPath);
    if (srcMat.empty())
    {
        cout << "图片读取失败，请检查路径: " << imgPath << endl;
        return -1;
    }
    cout << "成功加载图像: " << imgPath
         << " (" << srcMat.cols << " x " << srcMat.rows
         << ", channels = " << srcMat.channels() << ")" << endl;

    // ------------------------------------------------------------
    // 练习 1：Gamma 矫正（遍历所有像素 vs 查表法 LUT）
    // ------------------------------------------------------------
    const double testGamma = 0.25;
    Mat gammaPixelMat, gammaLutMat;

    double t1 = static_cast<double>(getTickCount());
    gammaCorrectionPixel(srcMat, gammaPixelMat, testGamma);
    double timePixelMs = (static_cast<double>(getTickCount()) - t1) * 1000.0 / getTickFrequency();

    double t2 = static_cast<double>(getTickCount());
    gammaCorrectionLUT(srcMat, gammaLutMat, testGamma);
    double timeLutMs = (static_cast<double>(getTickCount()) - t2) * 1000.0 / getTickFrequency();

    // 验证两种方法的结果是否完全一致
    Mat diffMat;
    absdiff(gammaPixelMat, gammaLutMat, diffMat);
    double maxDiff = 0.0;
    minMaxLoc(diffMat.reshape(1), nullptr, &maxDiff);

    cout << "\n[练习 1] Gamma 矫正 (gamma = " << testGamma << "):" << endl;
    cout << "  方法一（遍历像素）耗时: " << timePixelMs << " ms" << endl;
    cout << "  方法二（查表法 LUT）耗时: " << timeLutMs << " ms" << endl;
    cout << "  两种方法最大像素差值: " << maxDiff << endl;

    // ------------------------------------------------------------
    // 练习 2：3 通道图像直方图均衡化
    // ------------------------------------------------------------
    Mat eqColorMat;
    equalizeHistColor(srcMat, eqColorMat);
    cout << "\n[练习 2] 3 通道图像直方图均衡化完成。" << endl;

    // ------------------------------------------------------------
    // 练习 3：使用 Gamma 矫正揭示曝光不足区域中的隐藏文字
    // 设置 gamma < 1（如 0.30）可有效提亮暗部细节，清晰显示右侧隐藏文字
    // ------------------------------------------------------------
    const double bestGamma = 0.30;
    Mat hiddenInfoMat;
    gammaCorrectionLUT(srcMat, hiddenInfoMat, bestGamma);
    cout << "\n[练习 3] Gamma 矫正 (gamma = " << bestGamma
         << ") 已增强暗部细节，右侧隐藏文字为：李竹老师超级帅" << endl;

    if (noGui)
    {
        imwrite("out_ex1_gamma_pixel.jpg", gammaPixelMat);
        imwrite("out_ex1_gamma_lut.jpg", gammaLutMat);
        imwrite("out_ex2_equalize_color.jpg", eqColorMat);
        imwrite("out_ex3_hidden_text.jpg", hiddenInfoMat);
        cout << "已保存输出图像到当前工作目录。" << endl;
        return 0;
    }

    // 注：imshow 窗口标题走 Win32 ANSI 接口，统一用英文标题防止乱码
    imshow("0. Original Image", srcMat);
    imshow("1. Ex1 Gamma Pixel (gamma=0.25)", gammaPixelMat);
    imshow("2. Ex1 Gamma LUT (gamma=0.25)", gammaLutMat);
    imshow("3. Ex2 3-Channel EqualizeHist", eqColorMat);

    // 练习 3 带滑动条的交互窗口，可实时微调 gamma 参数
    const string ex3Win = "4. Ex3 Hidden Text (Gamma Trackbar)";
    namedWindow(ex3Win, WINDOW_AUTOSIZE);
    GammaCallbackData cbData{ srcMat, ex3Win };
    int initGammaPos = static_cast<int>(bestGamma * 100); // 默认 0.30
    createTrackbar("Gamma x100", ex3Win, nullptr, 300, onGammaTrackbar, &cbData);
    setTrackbarPos("Gamma x100", ex3Win, initGammaPos);
    onGammaTrackbar(initGammaPos, &cbData);

    cout << "\n提示：可在窗口 \"" << ex3Win
         << "\" 中拖动滑动条调整 Gamma 值，按任意键退出..." << endl;
    waitKey(0);
    return 0;
}
