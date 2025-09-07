import os
# CSV文件读写模块，用于处理CSV格式数据
import csv
# 时间相关操作模块，提供各种时间相关的函数
import time
# 数值计算基础库，支持大型多维数组和矩阵运算
import numpy as np
# 阿里云大模型服务SDK，用于调用通义千问等大模型
import dashscope
# 网络套接字编程模块，用于实现网络通信
import socket
# 正则表达式模块，用于字符串模式匹配和处理
import re
# HTTP协议状态码模块，提供标准HTTP状态码常量
from http import HTTPStatus
# DrissionPage浏览器自动化库，用于网页操作和自动化测试
from DrissionPage import WebPage, ChromiumOptions, ChromiumPage
# MySQL数据库连接错误处理模块
from pymysql import Error
# MySQL数据库连接库，用于与MySQL数据库交互
import pymysql
# 系统信息监控模块，用于获取系统进程和资源使用情况
import psutil
# HTTP客户端库，用于发送HTTP请求
import httpx
# Coze平台Python SDK，用于与Coze大模型平台交互
from cozepy import Coze, TokenAuth, Message
# 随机数生成模块，用于生成各种分布的随机数
import random
# HTTP请求库，用于发送网络请求
import requests
# GUI自动化模块，用于控制鼠标、键盘等图形界面操作
import pyautogui
# 剪贴板操作模块，用于读写系统剪贴板内容
import pyperclip
# 日期时间处理模块，用于处理日期和时间相关操作
from datetime import datetime
# JSON数据处理模块，用于JSON格式数据的编码和解码
import json

# 导入项目配置文件，包含项目所需的配置参数
from config import *


class DouyinAutomation:
    def __init__(self):
        self.video_url = None
        self.hot_data = []

    def kill_process_on_port(self, port):
        """终止占用指定端口的进程"""
        try:
            for proc in psutil.process_iter(['pid', 'name']):
                try:
                    connections = proc.net_connections()
                    for conn in connections:
                        if conn.laddr.port == port:
                            print(
                                f"发现端口 {port} 被进程 {proc.info['name']} (PID: {proc.info['pid']}) 占用，正在终止...")
                            proc.kill()
                            time.sleep(2)
                            return True
                except (psutil.AccessDenied, psutil.ZombieProcess):
                    pass
            return False
        except Exception as e:
            print(f"检查端口占用时出错: {e}")
            return False

    def find_available_port(self, start_port=9222, max_attempts=10):
        """查找可用的端口号"""
        for port in range(start_port, start_port + max_attempts):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(('localhost', port))
                    return port
                except OSError:
                    self.kill_process_on_port(port)
                    try:
                        s.bind(('localhost', port))
                        return port
                    except OSError:
                        continue
        return None

    class QwenAPI:
        def __init__(self, api_key=None):
            self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or DEFAULT_API_KEY
            if not self.api_key:
                raise ValueError("未找到有效的API密钥，请检查配置")

        def get_embedding(self, text):
            """获取文本的嵌入向量"""
            try:
                response = dashscope.TextEmbedding.call(
                    model=dashscope.TextEmbedding.Models.text_embedding_v1,
                    input=text,
                    api_key=self.api_key
                )
                if response.status_code == HTTPStatus.OK:
                    return response.output["embeddings"][0]["embedding"]
                else:
                    print(f"获取文本嵌入向量失败: {response.message}")
                    return None
            except Exception as e:
                print(f"获取文本嵌入向量失败: {e}")
                return None

    def cosine_similarity(self, vec1, vec2):
        """计算两个向量的余弦相似度"""
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        if len(v1) == 0 or len(v2) == 0:
            return 0
        if len(v1) != len(v2):
            return 0
        if np.all(v1 == 0) or np.all(v2 == 0):
            return 0
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        if norm_v1 == 0 or norm_v2 == 0:
            return 0
        return dot_product / (norm_v1 * norm_v2)

    def get_category_embeddings(self, qwen_api):
        """获取所有类别的嵌入向量"""
        category_embeddings = {}
        print("正在获取分类类别嵌入向量...")
        for category, description in CATEGORIES.items():
            embedding = qwen_api.get_embedding(f"{category}: {description}")
            if embedding:
                category_embeddings[category] = embedding
                print(f"成功获取 '{category}' 类别的嵌入向量")
            else:
                print(f"获取 '{category}' 类别的嵌入向量失败")
        return category_embeddings

    def classify_keyword(self, keyword, category_embeddings, qwen_api, threshold=0.5):
        """将关键词分类到最相似的类别"""
        if not category_embeddings:
            return "未分类"

        keyword_embedding = qwen_api.get_embedding(keyword)
        if not keyword_embedding:
            return "未分类"

        max_similarity = 0
        best_category = "未分类"

        for category, embedding in category_embeddings.items():
            similarity = self.cosine_similarity(keyword_embedding, embedding)
            if similarity > max_similarity and similarity >= threshold:
                max_similarity = similarity
                best_category = category

        return best_category

    def get_db_connection(self):
        """创建数据库连接"""
        connection = None
        try:
            connection = pymysql.connect(**DB_CONFIG)
            print("数据库连接成功")
        except Error as e:
            print(f"数据库连接失败: {e}")
        return connection

    def create_hot_table(self, connection):
        """创建热点数据表（添加分类字段）"""
        if not connection:
            return False
        try:
            cursor = connection.cursor()
            create_table_sql = """
                               CREATE TABLE IF NOT EXISTS douyin_hotwords \
                               ( \
                                   id \
                                   INT \
                                   PRIMARY \
                                   KEY \
                                   AUTO_INCREMENT, \
                                   rank_num \
                                   INT \
                                   NOT \
                                   NULL, \
                                   keyword \
                                   VARCHAR \
                               ( \
                                   255 \
                               ) NOT NULL,
                                   hot_value INT NOT NULL,
                                   category VARCHAR \
                               ( \
                                   50 \
                               ) DEFAULT '未分类',
                                   crawl_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                                   UNIQUE KEY unique_keyword \
                               ( \
                                   keyword \
                               )
                                   ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4; \
                               """
            cursor.execute(create_table_sql)
            connection.commit()
            print("数据表检查/创建成功（已添加分类字段）")
            return True
        except Error as e:
            print(f"创建表失败: {e}")
            return False

    def insert_hot_data(self, connection, hot_data):
        """插入热点数据到数据库（带分类功能）"""
        if not connection or not hot_data:
            return False

        qwen_api = self.QwenAPI()
        category_embeddings = self.get_category_embeddings(qwen_api)
        if not category_embeddings:
            print("无法获取分类嵌入向量，将使用默认分类'未分类'")

        try:
            cursor = connection.cursor()
            insert_sql = """
                         INSERT \
                         IGNORE INTO douyin_hotwords (rank_num, keyword, hot_value, category) 
                VALUES ( \
                         %s, \
                         %s, \
                         %s, \
                         %s \
                         ) \
                         """

            classified_data = []
            for item in hot_data:
                rank_num, keyword, hot_value = item
                category = "未分类"
                if category_embeddings:
                    category = self.classify_keyword(keyword, category_embeddings, qwen_api)

                classified_data.append((rank_num, keyword.strip(), hot_value, category))
                print(f"已分类关键词 '{keyword.strip()}' 为: {category}")

            cursor.executemany(insert_sql, classified_data)
            connection.commit()
            print(f"成功插入 {cursor.rowcount} 条数据（含分类信息）")
            return True
        except Error as e:
            print(f"数据插入失败: {e}")
            connection.rollback()
            return False

    def call_coze_api(self, prompt):
        """调用Coze API生成内容"""
        print(f"正在使用提示词调用Coze API: {prompt}")

        http_client = httpx.Client(timeout=3000)

        coze = Coze(
            auth=TokenAuth(token=COZE_API_TOKEN),
            base_url=COZE_API_BASE,
            http_client=http_client
        )

        try:
            response_text = ""
            for event in coze.chat.stream(
                    bot_id=COZE_BOT_ID,
                    user_id=COZE_USER_ID,
                    additional_messages=[Message.build_user_question_text(prompt)],
            ):
                if event.event == "conversation.message.delta":
                    print(event.message.content, end="", flush=True)
                    response_text += event.message.content

                if event.event == "conversation.chat.completed":
                    print("\ntoken usage:", event.chat.usage.token_count)

            return response_text
        except Exception as e:
            print(f"\n调用Coze API时发生异常: {e}")
            return None

    def download_video(self, url, save_path):
        """下载视频到本地"""
        try:
            os.makedirs(save_path, exist_ok=True)
            file_name = url.split("/")[-1] if "." in url.split("/")[
                -1] else f"{datetime.now().strftime('%Y%m%d%H%M%S')}.mp4"
            file_path = os.path.join(save_path, file_name)

            print(f"开始下载视频：{url}")
            response = requests.get(url, stream=True, timeout=30)
            with open(file_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)

            print(f"视频下载成功，保存至：{file_path}")
            return file_path
        except Exception as e:
            print(f"视频下载失败：{str(e)}")
            return None

    def upload_with_pyautogui(self, file_path):
        """使用pyautogui模拟键盘操作上传文件"""
        try:
            pyperclip.copy(file_path)
            time.sleep(1)

            pyautogui.hotkey('ctrl', 'v')
            time.sleep(1)

            pyautogui.press('enter')
            time.sleep(3)

            print("已尝试使用键盘操作上传文件")
            return True
        except Exception as e:
            print(f"使用键盘操作上传文件失败：{e}")
            return False

    def click_publish_button_precise(self, page):
        """精准定位发布按钮"""
        print("尝试精准定位发布按钮...")
        time.sleep(3)

        # 方法1: 使用精确的CSS选择器
        try:
            publish_btn = page.ele('css:button.button-dhlUZE.primary-cECiOJ.fixed-J9O8Yw', timeout=5)
            if publish_btn:
                print("通过精确CSS选择器找到发布按钮")
                publish_btn.click()
                print("已点击发布按钮")
                return True
        except Exception as e:
            print(f"精确CSS选择器失败: {e}")

        # 方法2: 使用XPath定位文本和类名
        try:
            publish_btn = page.ele('xpath://button[contains(@class, "button-dhlUZE") and contains(text(), "发布")]',
                                   timeout=3)
            if publish_btn:
                print("通过XPath找到发布按钮")
                publish_btn.click()
                print("已点击发布按钮")
                return True
        except Exception as e:
            print(f"XPath定位失败: {e}")

        # 方法3: 使用JavaScript直接操作DOM
        try:
            js_code = '''
            var buttons = document.querySelectorAll('button.button-dhlUZE.primary-cECiOJ.fixed-J9O8Yw');
            if (buttons.length > 0) {
                buttons[0].click();
                return true;
            }

            var allButtons = document.querySelectorAll('button');
            for (var i = 0; i < allButtons.length; i++) {
                if (allButtons[i].textContent === '发布') {
                    allButtons[i].click();
                    return true;
                }
            }
            return false;
            '''

            result = page.run_js(js_code)
            if result:
                print("通过JavaScript点击了发布按钮")
                return True
            else:
                print("JavaScript未找到发布按钮")
        except Exception as e:
            print(f"JavaScript执行失败: {e}")

        # 方法4: 使用样式特征定位
        try:
            buttons = page.eles('tag:button')
            for btn in buttons:
                try:
                    style = btn.attr('style')
                    if style and 'width: 120px' in style and 'height: 32px' in style:
                        print("通过样式特征找到发布按钮")
                        btn.click()
                        print("已点击发布按钮")
                        return True
                except:
                    continue
        except Exception as e:
            print(f"样式定位失败: {e}")

        print("所有精准定位方法均失败")
        return False

    def crawl_douyin_hotspots(self):
        """爬取抖音热点数据"""
        print("抖音热点爬取程序（带端口修复功能）开始执行...")

        port = self.find_available_port(9222)
        if not port:
            print("无法找到可用端口，请关闭占用9222-9232端口的程序后重试")
            return False

        print(f"找到可用端口: {port}")

        if not os.path.exists(BROWSER_PATH):
            print(f"浏览器路径不存在: {BROWSER_PATH}")
            print("请手动修改脚本中的browser_path变量为正确的浏览器路径")
            return False

        try:
            co = ChromiumOptions()
            co.set_browser_path(BROWSER_PATH)
            co.set_argument(f"--remote-debugging-port={port}")
            co.set_argument("--no-sandbox")
            co.set_argument("--disable-dev-shm-usage")
            co.set_argument("--disable-gpu")
            co.set_argument("--disable-extensions")
            co.headless(True)

            print("浏览器配置成功，正在初始化浏览器...")
            page = WebPage(chromium_options=co)
            print("浏览器初始化成功")

        except Exception as e:
            print(f"浏览器初始化失败: {str(e)}")
            print("请尝试以下解决方案:")
            print(f"1. 确认浏览器路径正确: {BROWSER_PATH}")
            print(f"2. 检查端口 {port} 是否被占用，可尝试重启电脑")
            print(f"3. 手动启动浏览器并添加参数:")
            print(f"   {BROWSER_PATH} --remote-debugging-port={port} --headless")
            return False

        connection = self.get_db_connection()
        if connection:
            self.create_hot_table(connection)
        else:
            print("数据库连接失败，无法继续执行")
            page.quit()
            return False

        try:
            print("正在访问抖音热点页面...")
            page.get('https://www.douyin.com/hot')
            page.wait.load_start()

            try:
                hot_list = page.wait.ele('#hot-search-list', timeout=20)
                print("热点列表加载成功")
            except:
                print("未找到热点列表元素，继续执行...")

            time.sleep(5)

            if hasattr(page, 'mode') and page.mode != 'd':
                page.change_mode()

            api_url = 'https://www.douyin.com/aweme/v1/web/hot/search/list/'
            params = {
                'device_platform': 'webapp',
                'aid': '6383',
                'channel': 'channel_pc_web',
                'detail_list': '1',
                'source': '6',
                'pc_client_type': '1',
                'version_code': '170400',
                'version_name': '17.4.0'
            }

            try:
                print("尝试获取API数据...")
                response = page.get(api_url, params=params)

                if hasattr(response, 'json'):
                    json_data = response.json()
                elif hasattr(page, 'json'):
                    json_data = page.json
                else:
                    try:
                        json_data = json.loads(response.text if hasattr(response, 'text') else str(response))
                    except:
                        json_data = {}
                        print("无法解析API响应数据")
            except Exception as e:
                print(f"API请求失败: {str(e)}")
                json_data = {}

            hot_data = []
            if json_data and json_data.get('data') and 'word_list' in json_data['data']:
                for item in json_data['data']['word_list']:
                    rank_num = item.get('position', 0)
                    keyword = item.get('word', '未知')
                    hot_value = item.get('hot_value', 0)

                    try:
                        rank_num = int(rank_num)
                        hot_value = int(hot_value)
                        hot_data.append((rank_num, keyword.strip(), hot_value))
                        print(f"爬取: 排名 {rank_num} - {keyword[:20]}...")
                    except ValueError:
                        print(f"跳过异常数据: 排名={rank_num}, 热度={hot_value}")
                        continue

            if not hot_data:
                print("尝试从页面元素中获取热点数据...")
                try:
                    hot_items = page.eles('.bQNkHmPk')
                    for item in hot_items:
                        try:
                            rank_elem = item.ele('.bQNkHmPk-index')
                            keyword_elem = item.ele('.bQNkHmPk-title')
                            hot_elem = item.ele('.bQNkHmPk-hotValue')

                            if rank_elem and keyword_elem:
                                rank_num = int(rank_elem.text.strip('.'))
                                keyword = keyword_elem.text
                                hot_value = int(hot_elem.text) if hot_elem else 0

                                hot_data.append((rank_num, keyword.strip(), hot_value))
                                print(f"从页面获取: 排名 {rank_num} - {keyword[:20]}...")
                        except:
                            continue
                except Exception as e:
                    print(f"从页面元素获取数据失败: {e}")

            if hot_data:
                with open('抖音热点热词分类.csv', 'w', encoding='utf-8-sig', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['排名', '热词', '热度值', '分类'])

                    qwen_api = self.QwenAPI()
                    category_embeddings = self.get_category_embeddings(qwen_api)
                    for item in hot_data:
                        rank_num, keyword, hot_value = item
                        category = "未分类"
                        if category_embeddings:
                            category = self.classify_keyword(keyword, category_embeddings, qwen_api)
                        writer.writerow([rank_num, keyword, hot_value, category])

                print(f"已保存 {len(hot_data)} 条带分类的数据到CSV")

                if connection:
                    self.insert_hot_data(connection, hot_data)

                # 用户需求：抽取热词后关闭数据库连接
                if connection:
                    connection.close()
                    print("已在抽取热词后关闭数据库连接")

                if hot_data:
                    random_keyword = random.choice(hot_data)[1]
                    print(f"\n随机选择的热词: {random_keyword}")

                    coze_response = self.call_coze_api(random_keyword)

                    if coze_response:
                        with open('coze_response.txt', 'w', encoding='utf-8') as f:
                            f.write(f"提示词: {random_keyword}\n\n")
                            f.write(f"Coze响应: {coze_response}")
                        print("Coze响应已保存到 coze_response.txt")

                        # 从Coze响应中提取视频URL（使用正则表达式匹配URL）
                        url_pattern = r'https?://[^\s]+?\.mp4'
                        match = re.search(url_pattern, coze_response)
                        if match:
                            self.video_url = match.group(0)
                            print(f"从Coze响应中提取到视频URL: {self.video_url}")
                        else:
                            print("未从Coze响应中找到视频URL")
                            self.video_url = ""  # 避免None

                        # 将视频URL保存到文件，添加None检查
                        if self.video_url:
                            with open('video_url.txt', 'w', encoding='utf-8') as f:
                                f.write(self.video_url)
                            print(f"视频URL已保存到文件: {self.video_url}")
                        else:
                            print("视频URL为空，未保存到文件")
            else:
                print("未获取到有效热点数据")
                return False

            self.hot_data = hot_data
            return True

        except Exception as e:
            print(f"爬取过程失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
        finally:
            page.quit()
            # 移除finally中的数据库关闭，已在抽取热词后关闭
            print("浏览器已关闭")

    def publish_to_douyin(self, video_path):
        """发布视频到抖音"""
        page = ChromiumPage()

        try:
            print("打开抖音创作平台...")
            page.get("https://creator.douyin.com/creator-micro/home")

            print("请在30秒内使用抖音APP扫码登录...")
            time.sleep(SCAN_WAIT_TIME)

            if not page.ele('text:创作服务平台', timeout=10):
                print("登录失败，请检查扫码是否成功")
                return False

            print("进入视频发布页面...")
            page.ele('text:发布视频').click()
            page.wait.load_start()

            print("上传视频中...")
            try:
                upload_area = page.ele('text:点击上传', timeout=10) or page.ele('text:或将视频拖到此处', timeout=5)
                if upload_area:
                    upload_area.click()
                    print("已点击上传区域")
                    time.sleep(2)
                    self.upload_with_pyautogui(video_path)
            except:
                print("无法点击上传区域，尝试其他方法")

            try:
                upload_ele = page.ele('tag:input@@type=file', timeout=5)
                if upload_ele:
                    js_escaped_path = video_path.replace('\\', '\\\\')
                    js_code = f'''
                    var input = arguments[0];
                    input.value = "{js_escaped_path}";
                    var event = new Event('change', {{ bubbles: true }});
                    input.dispatchEvent(event);
                    '''
                    page.run_js(js_code, upload_ele)
                    print("已尝试直接设置文件路径")
            except:
                print("无法直接设置文件路径")

            print("视频上传中，请耐心等待...")
            time.sleep(30)

            print("填写视频信息...")
            title_selectors = [
                'css:[placeholder*="标题"]',
                'css:[placeholder*="请输入"]',
                'css:div[contenteditable="true"]',
                'xpath://div[@contenteditable="true"]',
                'css:textarea',
                'tag:textarea'
            ]

            for selector in title_selectors:
                try:
                    title_ele = page.ele(selector, timeout=2)
                    if title_ele:
                        title_ele.input(TITLE)
                        print("标题填写成功")
                        break
                except:
                    continue
            else:
                print("未找到标题输入框")

            desc_selectors = [
                'css:[placeholder*="描述"]',
                'css:[placeholder*="添加描述"]',
                'css:textarea',
                'tag:textarea',
                'class:editor-kit-container',
                'class:zone-container',
                'class:editor',
                'css:div[contenteditable="true"]'
            ]

            for selector in desc_selectors:
                try:
                    desc_ele = page.ele(selector, timeout=2)
                    if desc_ele:
                        if 'contenteditable' in selector:
                            js_code = f'''
                            var editor = arguments[0];
                            editor.innerText = "{DESCRIPTION}";
                            '''
                            page.run_js(js_code, desc_ele)
                        else:
                            desc_ele.input(DESCRIPTION)
                        print("描述填写成功")
                        break
                except:
                    continue
            else:
                print("未找到描述输入框")

            if TAGS:
                try:
                    tag_selectors = [
                        'css:[placeholder*="话题"]',
                        'css:[placeholder*="添加话题"]',
                        'class:topic-input'
                    ]

                    for selector in tag_selectors:
                        try:
                            tag_input = page.ele(selector, timeout=2)
                            if tag_input:
                                tag_text = " ".join([f"#{tag}" for tag in TAGS])
                                tag_input.input(tag_text)
                                print("话题标签填写成功")
                                break
                        except:
                            continue
                    else:
                        print("未找到话题输入框，跳过添加话题")
                except Exception as e:
                    print(f"填写话题标签时出错：{e}")

            print("尝试发布视频...")
            time.sleep(5)

            if self.click_publish_button_precise(page):
                print("发布按钮点击成功")
                print(f"请在 {SCAN_WAIT_TIME} 秒内完成扫码验证...")
                time.sleep(SCAN_WAIT_TIME)

                try:
                    success_indicators = [
                        'text:发布成功',
                        'text:内容已提交',
                        'text:审核中',
                        'text:发布完成'
                    ]

                    for indicator in success_indicators:
                        if page.ele(indicator, timeout=5):
                            print("视频发布成功!")
                            return True
                except:
                    print("未检测到明确的成功提示，请手动确认发布状态")

                return True
            else:
                print("未能点击发布按钮，请手动操作")
                return False

        except Exception as e:
            print(f"发布过程出错：{str(e)}")
            return False
        finally:
            print("页面保持打开状态，请手动关闭浏览器")

    def run(self):
        """运行完整的自动化流程"""
        print("===== 抖音热点爬取与自动发布工具 =====\n")

        # 第一步：爬取热点数据
        print("1. 开始爬取抖音热点数据...")
        success = self.crawl_douyin_hotspots()
        if not success:
            print("热点数据爬取失败，程序终止")
            return

        # 第二步：下载视频
        print("\n2. 开始下载视频...")
        if not self.video_url:
            print("视频URL为空，无法下载视频")
            return

        video_path = self.download_video(self.video_url, SAVE_PATH)
        if not video_path:
            print("视频下载失败，程序终止")
            return

        # 第三步：发布视频
        print("\n3. 开始发布视频到抖音...")
        success = self.publish_to_douyin(video_path)

        if success:
            print("✅ 视频发布流程完成！请检查抖音账号确认发布状态。")
        else:
            print("❌ 视频发布可能失败，请检查日志并手动确认。")

        print("\n===== 程序执行完毕 =====")


if __name__ == "__main__":
    automation = DouyinAutomation()
    automation.run()
