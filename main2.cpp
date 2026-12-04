#include <opencv2/opencv.hpp>
#include <iostream>
#include <windows.h>
#include <cmath>
using namespace cv;
using namespace std;

// 倾斜照片转正：自动检测倾斜角 → 旋转校正 → 扩大画布避免裁切
int deskew(const string& path, Mat& resultImg)
{
    Mat srcMat = imread(path);
    if (srcMat.empty())
    {
        cout << "图片读取失败，请检查路径！" << endl;
        return -1;
    }

    // 1. 裁掉最外层黑框（截图时带的边框），避免旋转后变成斜线留在画面里
    const int CROP = 6;
    Mat img = srcMat(Rect(CROP, CROP, srcMat.cols - 2 * CROP, srcMat.rows - 2 * CROP)).clone();
    int w = img.cols, h = img.rows;

    // 2. Canny 提取边缘 + 霍夫直线检测，找出照片边线的倾斜角
    Mat grayMat;
    cvtColor(img, grayMat, COLOR_BGR2GRAY);
    Mat edges;
    Canny(grayMat, edges, 50, 150);

    vector<Vec4i> lines;
    HoughLinesP(edges, lines, 1, CV_PI / 180, 80, 200, 20);

    // 对每条长直线求它相对水平方向的偏角(0~90)：
    // 画布边框是 0°/90° 被排除；照片里的羽毛/背景斜线偏角很大也被排除；
    // 剩下的就是照片的外边线，偏角集中在同一个值上。
    vector<double> devs;
    for (size_t i = 0; i < lines.size(); i++)
    {
        double dx = lines[i][2] - lines[i][0];
        double dy = lines[i][3] - lines[i][1];
        double len = sqrt(dx * dx + dy * dy);
        if (len < 200) continue;
        double ang = atan2(dy, dx) * 180 / CV_PI;
        if (ang < 0) ang += 180;
        double dev = (ang <= 90) ? ang : ang - 90;  // 相对水平的偏角
        if (dev > 2 && dev < 15)                     // 照片边线的偏角范围
            devs.push_back(dev);
    }
    if (devs.empty())
    {
        cout << "未检测到倾斜角，图片可能已经是正的" << endl;
        img.copyTo(resultImg);
        return 0;
    }
    double angle = 0;
    for (size_t i = 0; i < devs.size(); i++) angle += devs[i];
    angle /= devs.size();
    cout << "检测到倾斜角: " << angle << " 度，样本线数: " << devs.size() << endl;

    // 3. 旋转校正：照片顶边右低，需逆时针旋转 +angle 才能转正
    //    顺时针(CV 里负角度)会越转越歪，这里必须用正角度
    //    同时扩大画布，避免旋转后照片四角被切掉
    double c = cos(angle * CV_PI / 180), s = sin(angle * CV_PI / 180);
    int newW = cvRound(h * s + w * c);
    int newH = cvRound(h * c + w * s);
    Mat M = getRotationMatrix2D(Point2f(w / 2.0, h / 2.0), angle, 1.0);
    M.at<double>(0, 2) += newW / 2.0 - w / 2.0;
    M.at<double>(1, 2) += newH / 2.0 - h / 2.0;

    Mat result;
    warpAffine(img, result, M, Size(newW, newH), INTER_CUBIC,
               BORDER_CONSTANT, Scalar(255, 255, 255));
    result.copyTo(resultImg);
    return 1;
}

int main()
{
    // 工程启用了 /utf-8 编译选项，字符串运行时是 UTF-8 字节，
    // 而控制台默认是 GBK 编码，必须切换到 UTF-8 中文才不会乱码
    SetConsoleOutputCP(CP_UTF8);

    // 倾斜照片转正（fangshe.jpg）
    Mat deskewResult;
    deskew("C:\\Users\\zhao2\\Desktop\\fangshe.jpg", deskewResult);

    cout << "按任意键退出..." << endl;

    // 注：imshow 窗口标题走 Win32 ANSI 接口（按 GBK 解析），而 /utf-8 下
    // 字符串是 UTF-8 字节，中文标题必然乱码，所以统一用英文标题
    if (!deskewResult.empty())
        imshow("Deskew Result", deskewResult);
    waitKey(0);
    return 0;
}
