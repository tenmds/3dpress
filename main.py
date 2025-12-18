import sys
import sqlite3
import csv
import numpy as np
import traceback
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
    QLineEdit, QPushButton, QComboBox, QDateEdit, QMessageBox,
    QFileDialog, QFrame, QFormLayout, QGroupBox, QSplitter, QToolButton
)
from PyQt6.QtCore import Qt, QDate, pyqtSignal, QSize
from PyQt6.QtGui import QIcon, QFont, QAction

import pyvista as pv
from pyvistaqt import QtInteractor

# --- 全局配置 ---
DB_FILE = "acupoints_system.db"
CSV_FILE = "acupoints_export.csv"


class AcupointSystem(QMainWindow):
    # 信号：用于将后台线程(3D拾取)的坐标安全传输到主线程(UI)
    signal_point_picked = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("三维穴位压痛阈值分析系统 (Professional)")
        self.resize(1600, 900)

        # 核心变量
        self.mesh = None  # 当前加载的模型
        self.reference_data = {}  # 内存中的穴位数据缓存 {name: [x,y,z]}
        self.selected_point = None  # 当前选中的坐标

        # Actors (3D 对象引用，用于移除/更新)
        self.actor_selection = None  # 选中的红球
        self.actor_heatmap = None  # 热力图

        # 信号连接
        self.signal_point_picked.connect(self.on_point_picked)

        self.init_db()
        self.init_ui()

    def init_db(self):
        """初始化数据库 (要求6)"""
        try:
            conn = sqlite3.connect(DB_FILE)
            cur = conn.cursor()
            cur.execute("""
                        CREATE TABLE IF NOT EXISTS records
                        (
                            id
                            INTEGER
                            PRIMARY
                            KEY
                            AUTOINCREMENT,
                            patient_id
                            TEXT,
                            point_name
                            TEXT,
                            side
                            TEXT,
                            threshold
                            REAL,
                            record_date
                            TEXT,
                            pos_x
                            REAL,
                            pos_y
                            REAL,
                            pos_z
                            REAL
                        )
                        """)
            conn.commit()

            # 加载历史数据到内存，用于自动匹配和反向查找
            cur.execute("SELECT point_name, pos_x, pos_y, pos_z FROM records WHERE pos_x IS NOT NULL")
            for r in cur.fetchall():
                name, x, y, z = r
                if name:
                    self.reference_data[name] = np.array([x, y, z], dtype=float)
            conn.close()
        except Exception as e:
            print(f"Database Error: {e}")

    def init_ui(self):
        # 主窗口容器
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # === 界面分割 (要求1: 左边3D，右边信息) ===
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- 左侧区域容器 ---
        left_container = QFrame()
        left_layout = QHBoxLayout(left_container)  # 使用HBox放置工具栏和3D图
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # [要求5] 左侧的最左边功能按钮栏
        toolbar_frame = QFrame()
        toolbar_frame.setFixedWidth(60)
        toolbar_frame.setStyleSheet("background-color: #333; border-right: 1px solid #555;")
        tb_layout = QVBoxLayout(toolbar_frame)
        tb_layout.setContentsMargins(5, 10, 5, 10)
        tb_layout.setSpacing(15)

        # 添加工具栏按钮
        self.add_tool_btn(tb_layout, "📂", "导入模型", self.load_model_dialog)
        self.add_tool_btn(tb_layout, "↺", "复位视图", self.reset_view)  # 要求5-1
        self.add_tool_btn(tb_layout, "🔍", "放大选点", self.zoom_in)  # 要求5-2
        self.add_tool_btn(tb_layout, "🔄", "旋转模式", self.set_rotate_mode)  # 要求5-3
        self.add_tool_btn(tb_layout, "🎯", "选点模式", self.set_select_mode)
        self.add_tool_btn(tb_layout, "🔥", "热力图", self.toggle_heatmap)  # 要求7

        tb_layout.addStretch()
        left_layout.addWidget(toolbar_frame)

        # 3D 显示区域
        self.plotter = QtInteractor(left_container)
        self.plotter.set_background("#eef2f5")  # 浅灰色背景，护眼
        self.plotter.add_text("请点击左侧 [📂] 导入 GLB/GLTF 模型", position='upper_right', font_size=10)
        left_layout.addWidget(self.plotter.interactor)

        splitter.addWidget(left_container)

        # --- 右侧区域容器 (信息输入) ---
        right_container = QFrame()
        right_container.setMinimumWidth(350)
        right_container.setMaximumWidth(450)
        right_container.setStyleSheet("background-color: white; border-left: 1px solid #ccc;")
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(20, 30, 20, 30)

        # 标题
        lbl_title = QLabel("穴位信息录入")
        lbl_title.setFont(QFont("Microsoft YaHei", 16, QFont.Weight.Bold))
        lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(lbl_title)
        right_layout.addSpacing(20)

        # 表单 (要求1)
        form = QFormLayout()
        form.setSpacing(15)

        self.inp_pid = QLineEdit()
        self.inp_pid.setPlaceholderText("例如: P-2023001")
        form.addRow("患者 ID:", self.inp_pid)

        # [要求2] 穴位名称输入 (支持回车定位)
        name_layout = QHBoxLayout()
        self.inp_name = QLineEdit()
        self.inp_name.setPlaceholderText("输入名称回车可定位")
        self.inp_name.returnPressed.connect(self.locate_point_by_name)  # 输入名称反向查找
        name_layout.addWidget(self.inp_name)
        btn_search = QPushButton("定位")
        btn_search.setFixedWidth(50)
        btn_search.clicked.connect(self.locate_point_by_name)
        name_layout.addWidget(btn_search)
        form.addRow("穴位名称:", name_layout)

        self.inp_side = QComboBox()
        self.inp_side.addItems(["左 (Left)", "右 (Right)", "中 (Center)"])
        form.addRow("穴位位置:", self.inp_side)

        self.inp_threshold = QLineEdit()
        self.inp_threshold.setPlaceholderText("单位: kg/cm²")
        form.addRow("压痛阈值:", self.inp_threshold)

        self.inp_date = QDateEdit(QDate.currentDate())
        self.inp_date.setDisplayFormat("yyyy-MM-dd")
        form.addRow("检测日期:", self.inp_date)

        right_layout.addLayout(form)

        # 状态显示
        self.lbl_status = QLabel("就绪")
        self.lbl_status.setStyleSheet("color: gray; font-size: 11px; margin-top: 10px;")
        right_layout.addWidget(self.lbl_status)

        right_layout.addStretch()

        # [要求6] 保存按钮
        btn_save = QPushButton("💾 保存数据")
        btn_save.setMinimumHeight(50)
        btn_save.setStyleSheet("""
            QPushButton { background-color: #2196F3; color: white; font-weight: bold; font-size: 14px; border-radius: 5px; }
            QPushButton:hover { background-color: #1976D2; }
        """)
        btn_save.clicked.connect(self.save_data)
        right_layout.addWidget(btn_save)

        splitter.addWidget(right_container)

        # 设置分割器比例
        splitter.setStretchFactor(0, 7)  # 左边占7
        splitter.setStretchFactor(1, 3)  # 右边占3

        main_layout.addWidget(splitter)

    def add_tool_btn(self, layout, text, tip, slot):
        """辅助函数：添加左侧工具栏按钮"""
        btn = QPushButton(text)
        btn.setToolTip(tip)
        btn.setFixedSize(40, 40)
        btn.setFont(QFont("Arial", 14))
        btn.setStyleSheet("""
            QPushButton { background-color: #444; color: white; border-radius: 5px; border: none; }
            QPushButton:hover { background-color: #666; }
            QPushButton:pressed { background-color: #888; }
        """)
        btn.clicked.connect(slot)
        layout.addWidget(btn)

    # === 核心功能逻辑 ===

    def load_model_dialog(self):
        """[要求4] 导入 GLTF/GLB 或其他模型"""
        fname, _ = QFileDialog.getOpenFileName(self, "选择模型", "",
                                               "3D Model (*.glb *.gltf *.obj *.stl *.vtk);;All Files (*)")
        if fname:
            self.load_model(fname)

    def load_model(self, path):
        try:
            self.plotter.clear()
            self.actor_selection = None
            self.actor_heatmap = None

            # 读取模型
            mesh = pv.read(path)

            # [关键] 针对 GLB 的防崩溃处理：合并多块网格
            if isinstance(mesh, pv.MultiBlock):
                mesh = mesh.combine()

            self.mesh = mesh
            self.plotter.add_mesh(self.mesh, color="#f4e4d6", smooth_shading=True)
            self.plotter.reset_camera()

            self.lbl_status.setText(f"已加载: {Path(path).name}")

            # 默认进入选点模式
            self.set_select_mode()

        except Exception as e:
            QMessageBox.critical(self, "错误", f"模型加载失败: {str(e)}")

    def set_rotate_mode(self):
        """[要求5-3] 旋转模式"""
        self.plotter.disable_picking()
        self.plotter.enable_trackball_style()
        self.lbl_status.setText("模式: 旋转/浏览")

    def set_select_mode(self):
        """[要求2] 开启模型选点"""
        if not self.mesh: return
        self.plotter.disable_picking()
        # use_mesh=False 防止闪退，只获取坐标
        self.plotter.enable_point_picking(
            callback=self._picking_callback_thread,
            use_mesh=False, show_message=False, show_point=False, left_clicking=True
        )
        self.lbl_status.setText("模式: 点击模型选择穴位")

    def _picking_callback_thread(self, point):
        """后台线程：拾取坐标"""
        if point is not None:
            self.signal_point_picked.emit(list(point))

    def on_point_picked(self, point_list):
        """主线程：处理选点，高亮，自动填表"""
        point = np.array(point_list)
        self.selected_point = point

        # [要求3] 选中的穴位高亮 (绘制红球)
        self.highlight_point(point)

        # 尝试从历史数据中匹配名称 (自动填充)
        matched_name = self.find_nearest_acupoint_name(point)
        if matched_name:
            self.inp_name.setText(matched_name)
            self.lbl_status.setText(f"自动识别: {matched_name}")
        else:
            self.lbl_status.setText(f"选中新位置: {point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f}")

        # 自动判断左右
        if point[0] > 0.5:
            self.inp_side.setCurrentIndex(0)  # 左 (根据模型坐标系调整)
        elif point[0] < -0.5:
            self.inp_side.setCurrentIndex(1)  # 右
        else:
            self.inp_side.setCurrentIndex(2)

    def highlight_point(self, point):
        """在 3D 视图中绘制高亮球"""
        if self.actor_selection:
            self.plotter.remove_actor(self.actor_selection)

        # 动态计算球半径 (模型大小的 1.5%)
        radius = self.mesh.length * 0.015 if self.mesh else 1.0
        sphere = pv.Sphere(radius=radius, center=point)
        self.actor_selection = self.plotter.add_mesh(sphere, color='red', render=False)
        self.plotter.render()

    def find_nearest_acupoint_name(self, current_pt):
        """根据坐标找名字"""
        min_dist = float('inf')
        best_name = None
        # 根据模型大小设定判定阈值
        threshold = self.mesh.length * 0.02 if self.mesh else 5.0

        for name, coord in self.reference_data.items():
            dist = np.linalg.norm(current_pt - coord)
            if dist < min_dist:
                min_dist = dist
                best_name = name

        if min_dist < threshold:
            return best_name
        return None

    # === [要求2 & 3] 输入名称定位穴位 ===
    def locate_point_by_name(self):
        name = self.inp_name.text().strip()
        if not name: return

        if name in self.reference_data:
            coord = self.reference_data[name]
            self.selected_point = coord
            self.highlight_point(coord)
            # 自动把视角移过去
            self.plotter.camera.focal_point = coord
            self.lbl_status.setText(f"已定位: {name}")
        else:
            QMessageBox.information(self, "提示", f"数据库中未找到 '{name}' 的位置信息。\n请先在模型上点击并保存一次。")

    # === [要求5] 视图控制 ===
    def reset_view(self):
        """[要求5-1] 复位视图"""
        self.plotter.reset_camera()

    def zoom_in(self):
        """[要求5-2] 放大 (聚焦到当前选点或中心)"""
        if self.selected_point is not None:
            self.plotter.camera.focal_point = self.selected_point
            self.plotter.camera.zoom(1.5)
        else:
            self.plotter.camera.zoom(1.5)

    # === [要求6] 保存数据 ===
    def save_data(self):
        pid = self.inp_pid.text()
        name = self.inp_name.text()
        val_str = self.inp_threshold.text()
        side = self.inp_side.currentText()
        date_str = self.inp_date.text()

        if not pid or not name or not val_str:
            QMessageBox.warning(self, "缺失", "请填写完整信息 (ID, 名称, 阈值)")
            return

        try:
            val = float(val_str)
        except:
            QMessageBox.warning(self, "错误", "阈值必须是数字")
            return

        x, y, z = 0.0, 0.0, 0.0
        if self.selected_point is not None:
            x, y, z = self.selected_point

        try:
            # 1. 存入数据库
            conn = sqlite3.connect(DB_FILE)
            cursor = conn.cursor()
            cursor.execute("""
                           INSERT INTO records (patient_id, point_name, side, threshold, record_date, pos_x, pos_y,
                                                pos_z)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                           """, (pid, name, side, val, date_str, float(x), float(y), float(z)))
            conn.commit()
            conn.close()

            # 2. [要求6] 导出到本地文件 (CSV)
            file_exists = Path(CSV_FILE).exists()
            with open(CSV_FILE, 'a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["PatientID", "PointName", "Side", "Threshold", "Date", "X", "Y", "Z"])
                writer.writerow([pid, name, side, val, date_str, x, y, z])

            # 3. 更新内存引用 (让系统越来越聪明)
            self.reference_data[name] = np.array([x, y, z])

            QMessageBox.information(self, "成功", "数据已保存至数据库和CSV文件。")
            self.lbl_status.setText(f"数据已保存: {name} = {val}")

        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))

    # === [要求7] 热力图 ===
    def toggle_heatmap(self):
        """展示压痛阈值热力图"""
        if self.actor_heatmap:
            # 如果已有热力图，则清除 (Toggle功能)
            self.plotter.remove_actor(self.actor_heatmap)
            self.actor_heatmap = None
            self.lbl_status.setText("热力图已隐藏")
            return

        # 获取数据
        try:
            conn = sqlite3.connect(DB_FILE)
            cur = conn.cursor()
            cur.execute("SELECT pos_x, pos_y, pos_z, threshold FROM records WHERE pos_x IS NOT NULL")
            rows = cur.fetchall()
            conn.close()

            if not rows:
                QMessageBox.information(self, "提示", "暂无数据可生成热力图")
                return

            points = np.array([[r[0], r[1], r[2]] for r in rows])
            values = np.array([r[3] for r in rows])

            # 创建点云数据
            cloud = pv.PolyData(points)
            cloud["PainThreshold"] = values  # 设置标量值

            # 使用高斯平滑或球体符号化来显示热力
            radius = self.mesh.length * 0.02 if self.mesh else 0.5

            # 这里使用 Glyph (球体) 方式展示，颜色代表数值大小
            self.actor_heatmap = self.plotter.add_mesh(
                cloud.glyph(geom=pv.Sphere(radius=radius), scale=False),
                scalars="PainThreshold",
                cmap="jet",  # 蓝-红 热力色谱
                opacity=0.8,
                render_points_as_spheres=True,
                stitle="阈值(kg)"
            )
            self.lbl_status.setText("热力图已显示")

        except Exception as e:
            QMessageBox.warning(self, "错误", f"热力图生成失败: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)

    # 设置应用样式
    app.setStyle("Fusion")

    window = AcupointSystem()
    window.show()
    sys.exit(app.exec())