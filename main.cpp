#include <opencv2/opencv.hpp>
#include <iostream>
#include <windows.h>
using namespace cv;
using namespace std;

// 书本转正：蓝色封面分割 → 多边形逼近取真实四角 → 透视变换拉成正矩形
// 说明：书是斜拍在木纹桌面上的，若只用旋转，木纹背景会跟着一起转；
//       透视变换直接把书面四角映射到正矩形，四边横平竖直且无背景残留。
int deskewBook(const string& path, Mat& resultImg)
{
    Mat src = imread(path);
    if (src.empty())
    {
        cout << "图片读取失败，请检查路径！" << endl;
        return -1;
    }

    // 1. HSV 颜色分割：把蓝色封面从木纹背景里抠出来
    Mat hsv;
    cvtColor(src, hsv, COLOR_BGR2HSV);
    Mat mask;
    inRange(hsv, Scalar(90, 60, 40), Scalar(130, 255, 255), mask);  // 蓝色的 H 范围

    // 闭运算：填补封面高光/反光区域造成的小空洞，让书面连成完整一块
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(25, 25));
    morphologyEx(mask, mask, MORPH_CLOSE, kernel);

    // 2. 找面积最大的轮廓 = 书本
    vector<vector<Point>> contours;
    findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (contours.empty())
    {
        cout << "未检测到书本封面，请检查蓝色阈值" << endl;
        src.copyTo(resultImg);
        return -1;
    }
    size_t best = 0;
    double maxArea = 0;
    for (size_t i = 0; i < contours.size(); i++)
    {
        double a = contourArea(contours[i]);
        if (a > maxArea) { maxArea = a; best = i; }
    }

    // 3. 用多边形逼近提取书面轮廓的真实角点，而不是 minAreaRect 的外推角。
    //    关键：书有透视变形（顶边短、底边长），minAreaRect 用矩形去套梯形，
    //    右上角会外推到蓝色区域外（落到木纹上），导致透视变换后木纹残留。
    //    approxPolyDP 取轮廓上真实存在的角点，四边才干净。
    vector<Point> approx;
    approxPolyDP(contours[best], approx, 0.04 * arcLength(contours[best], true), true);

    // 四角排序：x+y 最小=左上、最大=右下；x-y 最大=右上、最小=左下
    int tl = 0, br = 0, tr = 0, bl = 0;
    for (int i = 1; i < (int)approx.size(); i++)
    {
        if (approx[i].x + approx[i].y < approx[tl].x + approx[tl].y) tl = i;
        if (approx[i].x + approx[i].y > approx[br].x + approx[br].y) br = i;
        if (approx[i].x - approx[i].y > approx[tr].x - approx[tr].y) tr = i;
        if (approx[i].x - approx[i].y < approx[bl].x - approx[bl].y) bl = i;
    }
    Point2f srcQuad[4] = {
        Point2f((float)approx[tl].x, (float)approx[tl].y),
        Point2f((float)approx[tr].x, (float)approx[tr].y),
        Point2f((float)approx[br].x, (float)approx[br].y),
        Point2f((float)approx[bl].x, (float)approx[bl].y)
    };

    // 目标矩形宽高：取上下边、左右边的平均长度
    double wTop = norm(srcQuad[1] - srcQuad[0]);
    double wBot = norm(srcQuad[2] - srcQuad[3]);
    double hLeft = norm(srcQuad[3] - srcQuad[0]);
    double hRight = norm(srcQuad[2] - srcQuad[1]);
    int W = cvRound((wTop + wBot) / 2);
    int H = cvRound((hLeft + hRight) / 2);

    // 4. 透视变换：书面四角 → 正矩形的四角
    Point2f dstQuad[4] = {
        Point2f(0, 0), Point2f((float)W - 1, 0),
        Point2f((float)W - 1, (float)H - 1), Point2f(0, (float)H - 1)
    };
    Mat M = getPerspectiveTransform(srcQuad, dstQuad);
    Mat result;
    warpPerspective(src, M, result, Size(W, H), INTER_CUBIC);

    cout << "书面四角: " << srcQuad[0] << " " << srcQuad[1] << " "
         << srcQuad[2] << " " << srcQuad[3] << endl;
    cout << "转正后尺寸: " << W << " x " << H << endl;
    result.copyTo(resultImg);
    return 1;
}

int main()
{
    // 工程启用了 /utf-8 编译选项，字符串运行时是 UTF-8 字节，
    // 而控制台默认是 GBK 编码，必须切换到 UTF-8 中文才不会乱码
    SetConsoleOutputCP(CP_UTF8);

    // 书本转正（book.jpg）
    Mat result;
    deskewBook("C:\\Users\\zhao2\\Desktop\\book.jpg", result);

    cout << "按任意键退出..." << endl;

    // 注：imshow 窗口标题走 Win32 ANSI 接口（按 GBK 解析），而 /utf-8 下
    // 字符串是 UTF-8 字节，中文标题必然乱码，所以统一用英文标题
    if (!result.empty())
        imshow("Book Deskew Result", result);
    waitKey(0);
    return 0;
}
