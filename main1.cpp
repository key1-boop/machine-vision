#include <opencv2/opencv.hpp>
#include <iostream>
#include <windows.h>
#include <cmath>
#include <algorithm>
using namespace cv;
using namespace std;

// 刀片直线边缘检测
// 只画直线边缘：外部上/下/右边 + 内部孔的上下两条横边；弧线和孔的竖边不画
int detectEdges(const string& path, Mat& resultImg)
{
    Mat srcMat = imread(path);
    if (srcMat.empty())
    {
        cout << "图片读取失败，请检查路径！" << endl;
        return -1;
    }

    // 关键：先平滑放大再检测。原图仅 108x48，如果直接放大用 INTER_NEAREST
    // 会马赛克化；用 INTER_CUBIC 平滑放大后检测，边缘才清晰
    const double SCALE = 7.0;  // 放大到约 760x340，接近目标效果图尺寸
    Mat bigMat;
    resize(srcMat, bigMat, Size(), SCALE, SCALE, INTER_CUBIC);

    Mat grayMat;
    cvtColor(bigMat, grayMat, COLOR_BGR2GRAY);

    // 放大图上的噪声用 5x5 高斯平滑
    Mat blurMat;
    GaussianBlur(grayMat, blurMat, Size(5, 5), 0);

    // Canny 提取边缘，供霍夫直线检测使用
    Mat edges;
    Canny(blurMat, edges, 40, 120);

    // 霍夫直线检测 HoughLinesP：只检测直线段，弯曲的圆弧不会被检出
    // threshold=25: 累加阈值；minLineLength=40: 最短线段；maxLineGap=25: 允许间隙
    vector<Vec4i> lines;
    HoughLinesP(edges, lines, 1, CV_PI / 180, 25, 40, 25);

    Mat result = bigMat.clone();
    Scalar yellow(0, 255, 255);  // BGR: 黄色
    int kept = 0;

    // ===== 第一部分：刀片外部直边（霍夫检测 + 共线段合并）=====
    // 刀片倾斜约 6.5°：上/下边沿此方向，右边沿 96°。
    // 左端弧线切线是 57°/113°，角度过滤时天然排除，实现"弧线不画"。
    struct Seg { Point p1, p2; double proj; };  // proj: 中点在法线方向的投影

    // 6.5° 方向：把所有横线按法线投影聚成组，每组拟合一根完整长线，
    // 再取投影最小(最上)和最大(最下)两根作为刀片上边和下边
    {
        double rad = 6.5 * CV_PI / 180;
        double nx = -sin(rad), ny = cos(rad);
        double vx = cos(rad), vy = sin(rad);
        vector<Seg> fam;
        for (size_t i = 0; i < lines.size(); i++)
        {
            Point p1(lines[i][0], lines[i][1]), p2(lines[i][2], lines[i][3]);
            double ang = atan2((double)(p2.y - p1.y), (double)(p2.x - p1.x)) * 180 / CV_PI;
            if (ang < 0) ang += 180;
            if (fabs(ang - 6.5) >= 8) continue;
            Point mid((p1.x + p2.x) / 2.0, (p1.y + p2.y) / 2.0);
            fam.push_back({ p1, p2, mid.x * nx + mid.y * ny });
        }
        sort(fam.begin(), fam.end(), [](const Seg& a, const Seg& b) { return a.proj < b.proj; });
        vector<pair<Point, Point>> edges;  // 拟合出的横边 + 其平均y(用于排序)
        vector<double> ys;
        vector<vector<Seg>> groups;
        if (!fam.empty()) groups.push_back(vector<Seg>{fam[0]});
        for (size_t i = 1; i < fam.size(); i++)
        {
            if (fam[i].proj - groups.back().back().proj < 25)
                groups.back().push_back(fam[i]);
            else
                groups.push_back(vector<Seg>{fam[i]});
        }
        for (size_t g = 0; g < groups.size(); g++)
        {
            double dsum = 0, pmin = 1e9, pmax = -1e9, ysum = 0;
            for (size_t k = 0; k < groups[g].size(); k++)
            {
                Seg s = groups[g][k];
                dsum += s.proj;
                ysum += (s.p1.y + s.p2.y) / 2.0;
                double pa = s.p1.x * vx + s.p1.y * vy;
                double pb = s.p2.x * vx + s.p2.y * vy;
                pmin = min(pmin, min(pa, pb));
                pmax = max(pmax, max(pa, pb));
            }
            if (pmax - pmin < 70) continue;
            double meanProj = dsum / groups[g].size();
            Point A(cvRound(meanProj * nx + pmin * vx), cvRound(meanProj * ny + pmin * vy));
            Point B(cvRound(meanProj * nx + pmax * vx), cvRound(meanProj * ny + pmax * vy));
            edges.push_back({ A, B });
            ys.push_back(ysum / groups[g].size());
        }
        // 只画最上、最下两根横线（中间的孔横线交给下面的轮廓法处理）
        if (edges.size() >= 2)
        {
            int top = min_element(ys.begin(), ys.end()) - ys.begin();
            int bot = max_element(ys.begin(), ys.end()) - ys.begin();
            line(result, edges[top].first, edges[top].second, yellow, 4, LINE_AA);
            line(result, edges[bot].first, edges[bot].second, yellow, 4, LINE_AA);
            kept += 2;
        }
    }

    // 96° 方向：取最右侧一根竖线作为刀片右边缘
    {
        int bestX = -1; Point A, B;
        for (size_t i = 0; i < lines.size(); i++)
        {
            Point p1(lines[i][0], lines[i][1]), p2(lines[i][2], lines[i][3]);
            double ang = atan2((double)(p2.y - p1.y), (double)(p2.x - p1.x)) * 180 / CV_PI;
            if (ang < 0) ang += 180;
            if (fabs(ang - 96.0) >= 8) continue;
            if (max(p1.x, p2.x) > bestX) { bestX = max(p1.x, p2.x); A = p1; B = p2; }
        }
        if (bestX > 0) { line(result, A, B, yellow, 4, LINE_AA); kept++; }
    }

    // ===== 第二部分：内部矩形孔（轮廓拟合矩形，只取上下两条横边）=====
    // 孔的横向边缘对比度低、霍夫漏检，改用轮廓拟合四边形更可靠；
    // 按 y 排序后只画上面两点和下面两点连成的边，左右短竖边不画。
    Mat binaryMat;
    threshold(blurMat, binaryMat, 0, 255, THRESH_BINARY | THRESH_OTSU);
    vector<vector<Point>> contours;
    findContours(binaryMat, contours, RETR_LIST, CHAIN_APPROX_NONE);
    for (size_t i = 0; i < contours.size(); i++)
    {
        double area = contourArea(contours[i]);
        // 内部孔面积约为 23000（放大后），据此把它和噪点、外轮廓区分开
        if (area < 8000 || area > 150000) continue;
        vector<Point> approx;
        approxPolyDP(contours[i], approx, 0.02 * arcLength(contours[i], true), true);
        if (approx.size() != 4) continue;  // 矩形必须拟合出4个顶点

        vector<Point> v = approx;
        sort(v.begin(), v.end(), [](const Point& a, const Point& b) { return a.y < b.y; });
        // v[0],v[1] 是上边两点，v[2],v[3] 是下边两点
        line(result, v[0], v[1], yellow, 4, LINE_AA);
        line(result, v[2], v[3], yellow, 4, LINE_AA);
        kept += 2;
    }

    cout << "YUAN.jpg 检测到的直线边缘数: " << kept << endl;
    result.copyTo(resultImg);
    return kept;
}

int main()
{
    // 工程启用了 /utf-8 编译选项，字符串运行时是 UTF-8 字节，
    // 而控制台默认是 GBK 编码，必须切换到 UTF-8 中文才不会乱码
    SetConsoleOutputCP(CP_UTF8);

    Mat edgeResult;
    detectEdges("C:\\Users\\zhao2\\Desktop\\YUAN.jpg", edgeResult);

    cout << "按任意键退出..." << endl;

    // 注：imshow 窗口标题走 Win32 ANSI 接口（按 GBK 解析），而 /utf-8 下
    // 字符串是 UTF-8 字节，中文标题必然乱码，所以统一用英文标题
    if (!edgeResult.empty())
        imshow("Edge Detect (YUAN)", edgeResult);
    waitKey(0);
    return 0;
}
