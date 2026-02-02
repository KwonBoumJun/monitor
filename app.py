from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from ultralytics import YOLO
import cv2
import numpy as np
import threading
import time
from datetime import datetime, timedelta
import queue
import asyncio
from typing import List, Dict, Any
import json
import logging
import os

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Smooth Cooking Monitor", version="1.0.0")

# 정적 파일 서빙 (HTML, CSS, JS)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# 요청/응답 모델
class StepRequest(BaseModel):
    step_number: int = None

class TimerRequest(BaseModel):
    action: str  # start, pause, resume

class SmoothCookingMonitor:
    def __init__(self):
        try:
            # Load models
            logger.info("Loading YOLO models...")
            self.pose_model = YOLO('yolov8n-pose.pt')
            self.object_model = YOLO('yolov8n.pt')
            logger.info("Models loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            self.pose_model = None
            self.object_model = None
        
        # Enhanced cooking-related class mappings
        self.cooking_classes = {
            'utensils': {
                39: 'bottle', 40: 'wine_glass', 41: 'cup', 42: 'fork',
                43: 'knife', 44: 'spoon', 45: 'bowl', 76: 'scissors'
            },
            'ingredients': {
                46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
                50: 'broccoli', 51: 'carrot', 52: 'hot_dog', 53: 'pizza',
                54: 'donut', 55: 'cake'
            },
            'appliances': {
                68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator'
            },
            'surfaces': {
                60: 'dining_table', 56: 'chair'
            }
        }
        
        # Enhanced recipe steps with timers
        self.recipe_steps = [
            {
                "title": "Prepare Ingredients", 
                "instruction": "Wash and chop vegetables using knife and cutting board",
                "expected_utensils": ["knife", "bowl"],
                "expected_pose": "chopping",
                "timer_minutes": 5,
                "tips": "Take your time chopping vegetables evenly"
            },
            {
                "title": "Heat Pan", 
                "instruction": "Heat oil in pan over medium heat",
                "expected_utensils": ["bottle"],
                "expected_pose": "pouring",
                "timer_minutes": 2,
                "tips": "Watch for oil to shimmer when heated properly"
            },
            {
                "title": "Add Ingredients", 
                "instruction": "Add chopped ingredients to heated pan",
                "expected_utensils": ["bowl", "spoon"],
                "expected_pose": "pouring",
                "timer_minutes": 1,
                "tips": "Add ingredients carefully to avoid splashing"
            },
            {
                "title": "Cook and Stir", 
                "instruction": "Cook ingredients while stirring with wooden spoon",
                "expected_utensils": ["spoon"],
                "expected_pose": "stirring",
                "timer_minutes": 8,
                "tips": "Stir regularly to prevent burning"
            },
            {
                "title": "Serve", 
                "instruction": "Plate the finished dish using serving utensils",
                "expected_utensils": ["plate", "spoon"],
                "expected_pose": "plating",
                "timer_minutes": 2,
                "tips": "Let food cool slightly before serving"
            }
        ]
        
        # Current state
        self.current_step = 0
        self.current_pose = "no_activity"
        self.detected_utensils = [] #감지된 주방 도구, 재료, 가전제품 목록
        self.detected_ingredients = []
        self.detected_appliances = []
        self.step_confidence = 0 #현재 단계가 올바르게 수행되고 있다는 신뢰도
        self.utensil_confidence_frames = 0 #도구가 연속으로 감지된 프레임 수 (안정성 판단)
        
        # Timer functionality
        self.step_start_time = None
        self.timer_paused = False
        self.timer_remaining = 0
        self.timer_active = False #타이머 실행 중 여부
        
        # Frame smoothing
        self.detection_cache = { #감지 결과를 임시 저장하는 캐시 
                                #잦은 감지 결과 변동을 방지하기 위해 사용 
                                #0.5초 동안 동일한 결과 유지
            'pose': 'no_activity',
            'utensils': [],
            'ingredients': [],
            'appliances': [],
            'last_update': time.time()
        }
        self.cache_duration = 0.5
        
        # Thread safety
        self._lock = threading.Lock() #_lock: 여러 스레드가 동시에 데이터에 접근하는 것을 방지
                                      #데이터 손상이나 경쟁 조건(race condition)을 예방
        # Camera setup
        self._setup_camera()
        
        # Background task
        self._is_running = True #감지 작업 실행 상태 플래그
        self._detection_thread = threading.Thread(target=self._background_detection) #백그라운드에서 실행할 스레드 생성 #백그라운드에서 실행할 함수 지정
        self._detection_thread.daemon = True #메인 프로그램 종료 시 자동으로 종료되는 데몬 스레드
        self._detection_thread.start()

    def _setup_camera(self):
        """카메라 설정"""
        try:
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                raise Exception("Camera not found") #"카메라가 없을 때 'Camera not found'라는 메시지를 가진 예외를 만들어서 던져라"라는 뜻
            
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera.set(cv2.CAP_PROP_FPS, 30)
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            logger.info("Camera initialized successfully!")
            
        except Exception as e:
            logger.error(f"Camera error: {e}") #(print() 대신 logger.error()를 쓰는 건, 로그 관리용 라이브러리라서 더 깔끔하고 추적하기 쉽기 때문이에요.)
            self.camera = None

    def _background_detection(self):
        """백그라운드에서 지속적으로 객체 탐지 수행"""

        frame_count = 0  # 읽은 프레임 수를 세는 변수

        # _is_running이 True일 동안 계속 반복 (스레드가 돌아가는 동안)
        while self._is_running:
        
            # 카메라가 아직 설정되지 않았다면 잠깐 쉬었다가 다시 시도
            if self.camera is None:
                time.sleep(0.1)  # 0.1초(100ms) 기다림
                continue  # 다음 반복으로 넘어감

            # 카메라에서 프레임(영상 한 장)을 읽음
            ret, frame = self.camera.read()
        
            # 프레임을 읽지 못했을 경우 (카메라 오류 등)
            if not ret: #ret: 프레임 읽기에 성공했는지 여부 (True / False) #frame: 실제로 읽은 영상(이미지 데이터)
                time.sleep(0.1)
                continue  # 다음 반복으로 넘어감

            # 정상적으로 프레임을 읽었으면, 탐지(detection) 수행
            self._update_detections(frame)
            frame_count += 1  # 처리한 프레임 수 증가

            # CPU 사용량을 줄이기 위해 잠깐 멈춤
            # 0.03초 ≈ 33FPS (1초에 약 33장의 프레임을 처리)
            time.sleep(0.03)

    def _update_detections(self, frame):
        """Detection 업데이트 (스레드 안전)"""
        current_time = time.time()
        
        with self._lock:  
        # 스레드 충돌 방지용 락
            if self.pose_model and (current_time - self.detection_cache['last_update'] > 0.1):
                try:
                    # 포즈 감지 실행
                    pose_results = self.pose_model(frame, conf=0.3, imgsz=320,verbose=False)
                    for r in pose_results:
                        # 포즈 좌표가 있으면 분석 결과 저장
                        if r.keypoints is not None:
                            self.detection_cache['pose'] = self.analyze_pose_activity(r.keypoints.xy[0]) #첫 번째 사람의 모든 관절 좌표를 의미해요.r.keypoints.xy 자체가 [사람 수, keypoint 수, 2(x,y)] 형태로 되어 있을 때가 있습니다.
                            break
                except Exception as e:
                    # 에러 발생 시 로그 출력
                    logger.error(f"Pose detection error: {e}")

            # Object detection (덜 빈번하게)
            if self.object_model and current_time - self.detection_cache['last_update'] > 0.5:
                try:
                    object_results = self.object_model(frame, verbose=False, conf=0.3, imgsz=320)
                    utensils, ingredients, appliances = self.categorize_detections(object_results)
                
                    self.detection_cache['utensils'] = utensils
                    self.detection_cache['ingredients'] = ingredients
                    self.detection_cache['appliances'] = appliances
                    self.detection_cache['last_update'] = current_time
                
                    # 상태 업데이트 및 step 체크
                    self._update_state_and_check_step()
                
                except Exception as e:
                    logger.error(f"Object detection error: {e}")

    def _update_state_and_check_step(self):
        """상태 업데이트 및 step 진행 체크"""
        self.current_pose = self.detection_cache['pose']
        self.detected_utensils = self.detection_cache['utensils']
        self.detected_ingredients = self.detection_cache['ingredients']
        self.detected_appliances = self.detection_cache['appliances']
        
        self.check_utensil_match()

    def analyze_pose_activity(self, keypoints):
        """포즈 분석 (Flask 버전과 동일)"""
        try:
            if len(keypoints) < 11:
                return "no_activity"
            
            right_wrist = keypoints[10] #wrist=손목
            right_elbow = keypoints[8]
            left_wrist = keypoints[9]
            
            if (right_wrist[0] == 0 and right_wrist[1] == 0) or (right_elbow[0] == 0 and right_elbow[1] == 0):
                return "no_activity"
            
            wrist_elbow_dist = np.linalg.norm(right_wrist - right_elbow)
            
            if right_wrist[1] > right_elbow[1] + 30:
                if 40 < wrist_elbow_dist < 150:
                    return "chopping"
            elif 70 < wrist_elbow_dist < 200:
                if abs(right_wrist[1] - right_elbow[1]) < 70:
                    return "stirring"
            elif right_wrist[0] > right_elbow[0] + 50:
                return "pouring"
            elif left_wrist[0] != 0 and right_wrist[0] != 0:
                hand_distance = np.linalg.norm(left_wrist - right_wrist)
                if hand_distance < 180:
                    return "mixing"
            elif 25 < wrist_elbow_dist < 90:
                return "plating"
            
            return "general_activity"
                
        except Exception as e:
            return "no_activity"

    def categorize_detections(self, results):
        """Detection 분류 (Flask 버전과 동일)"""
        utensils = []
        ingredients = []
        appliances = []
        
        try:
            for r in results:
                if r.boxes is not None:
                    for box in r.boxes:
                        class_id = int(box.cls)
                        confidence = float(box.conf)
                        
                        if confidence > 0.3:
                            class_name = self.object_model.names[class_id]
                            detection_item = {
                                'name': class_name,
                                'confidence': confidence,
                                'bbox': box.xyxy[0].tolist()
                            }
                            
                            if class_id in self.cooking_classes['utensils']:
                                utensils.append(detection_item)
                            elif class_id in self.cooking_classes['ingredients']:
                                ingredients.append(detection_item)
                            elif class_id in self.cooking_classes['appliances']:
                                appliances.append(detection_item)
        
        except Exception as e:
            logger.error(f"Detection categorization error: {e}")
        
        return utensils, ingredients, appliances

    def start_step_timer(self):
        """타이머 시작"""
        if self.current_step < len(self.recipe_steps):
            current_step_data = self.recipe_steps[self.current_step]
            self.timer_remaining = current_step_data['timer_minutes'] * 60
            self.step_start_time = datetime.now()
            self.timer_active = True
            self.timer_paused = False
            logger.info(f"Timer started: {current_step_data['timer_minutes']} minutes")

    def pause_timer(self):
        """타이머 일시정지/재개"""
        self.timer_paused = not self.timer_paused

    def get_timer_status(self):
        """타이머 상태 조회"""
        if not self.timer_active or self.step_start_time is None:
            return {
                'active': False,
                'remaining_seconds': 0,
                'remaining_formatted': '00:00',
                'progress_percent': 0,
                'is_overtime': False
            }
        
        if self.timer_paused:
            remaining = self.timer_remaining
        else:
            elapsed = (datetime.now() - self.step_start_time).total_seconds()
            total_time = self.recipe_steps[self.current_step]['timer_minutes'] * 60
            remaining = max(0, total_time - elapsed)
        
        minutes = int(remaining // 60)
        seconds = int(remaining % 60)
        formatted_time = f"{minutes:02d}:{seconds:02d}"
        
        total_time = self.recipe_steps[self.current_step]['timer_minutes'] * 60
        progress = min(100, ((total_time - remaining) / total_time) * 100)
        
        is_overtime = remaining <= 0 and not self.timer_paused
        
        return {
            'active': True,
            'remaining_seconds': int(remaining),
            'remaining_formatted': formatted_time,
            'progress_percent': round(progress, 1),
            'is_overtime': is_overtime,
            'paused': self.timer_paused
        }

    def check_utensil_match(self):
        """도구 매칭 체크"""
        if self.current_step >= len(self.recipe_steps):
            return False
        
        current_step_data = self.recipe_steps[self.current_step]
        expected_utensils = current_step_data.get('expected_utensils', [])
        
        detected_names = [utensil['name'] for utensil in self.detected_utensils]
        
        utensil_match = any(
            any(expected in detected for detected in detected_names) 
            for expected in expected_utensils
        )
        
        pose_match = (self.current_pose == current_step_data.get('expected_pose', '') or
                     self.current_pose == 'general_activity')
        
        if utensil_match and pose_match:
            self.utensil_confidence_frames += 2
        elif utensil_match or pose_match:
            self.utensil_confidence_frames += 1
        else:
            self.utensil_confidence_frames = max(0, self.utensil_confidence_frames - 1)
        
        self.step_confidence = min(100, (self.utensil_confidence_frames / 30) * 100)
        
        timer_status = self.get_timer_status()
        if (self.utensil_confidence_frames >= 30 or
            (timer_status['active'] and timer_status['remaining_seconds'] <= 0)):
            self.next_step()
            
        return utensil_match or pose_match

    def get_current_status(self):
        """현재 상태 조회"""
        if self.current_step < len(self.recipe_steps):
            current_step_data = self.recipe_steps[self.current_step]
        else:
            current_step_data = {
                "title": "Recipe Complete!", 
                "instruction": "Enjoy your delicious meal!",
                "expected_utensils": [],
                "tips": "Great job completing the recipe!"
            }
        
        timer_status = self.get_timer_status()
        
        return {
            "step_number": self.current_step + 1,
            "total_steps": len(self.recipe_steps),
            "step_title": current_step_data["title"],
            "step_instruction": current_step_data["instruction"],
            "expected_utensils": current_step_data.get("expected_utensils", []),
            "tips": current_step_data.get("tips", ""),
            "current_pose": self.current_pose,
            "detected_utensils": [u['name'] for u in self.detected_utensils],
            "detected_ingredients": [i['name'] for i in self.detected_ingredients],
            "detected_appliances": [a['name'] for a in self.detected_appliances],
            "step_confidence": round(self.step_confidence, 1),
            "is_complete": self.current_step >= len(self.recipe_steps),
            "timer": timer_status
        }

    def next_step(self):
        """다음 단계로 이동"""
        if self.current_step < len(self.recipe_steps) - 1:
            self.current_step += 1
            self.utensil_confidence_frames = 0
            self.step_confidence = 0
            self.start_step_timer()
        else:
            self.timer_active = False

    def previous_step(self):
        """이전 단계로 이동"""
        if self.current_step > 0:
            self.current_step -= 1
            self.utensil_confidence_frames = 0
            self.step_confidence = 0
            self.start_step_timer()

    def reset(self):
        """리셋"""
        self.current_step = 0
        self.step_confidence = 0
        self.utensil_confidence_frames = 0
        self.timer_active = False
        self.timer_paused = False
        self.start_step_timer()

    async def generate_frames(self):
        """비동기 프레임 생성"""
        frame_count = 0
        
        while True:
            if self.camera is None:
                # 더미 프레임
                dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(dummy_frame, "No Camera Available", (150, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                ret, buffer = cv2.imencode('.jpg', dummy_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
                await asyncio.sleep(0.033)
                continue
            
            ret, frame = self.camera.read()
            if not ret:
                break
            
            # 상태 정보 가져오기
            with self._lock:
                status = self.get_current_status()
                detected_utensils = self.detected_utensils.copy()
                detected_ingredients = self.detected_ingredients.copy()
            
            # 바운딩 박스 그리기
            if frame_count % 2 == 0:
                # 도구 (파랑)
                for utensil in detected_utensils:
                    if utensil['confidence'] > 0.4:
                        bbox = utensil['bbox']
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(frame, f"{utensil['name']}", 
                                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                
                # 재료 (초록)
                for ingredient in detected_ingredients:
                    if ingredient['confidence'] > 0.4:
                        bbox = ingredient['bbox']
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"{ingredient['name']}", 
                                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            frame_count += 1
            
            # 텍스트 오버레이
            timer_status = status['timer']
            
            # 단계 정보
            cv2.putText(frame, f"Step {status['step_number']}: {status['step_title']}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # 타이머
            if timer_status['active']:
                timer_color = (0, 0, 255) if timer_status['is_overtime'] else (0, 255, 0)
                timer_text = f"Timer: {timer_status['remaining_formatted']}"
                if timer_status['paused']:
                    timer_text += " (PAUSED)"
                cv2.putText(frame, timer_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, timer_color, 2)
            
            # 포즈 및 신뢰도
            cv2.putText(frame, f"Pose: {status['current_pose']}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {status['step_confidence']}%", 
                       (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 프레임 인코딩
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# 모니터 인스턴스 생성
monitor = SmoothCookingMonitor()

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """메인 페이지 - templates/index.html 사용"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/status")
async def get_status():
    """현재 상태 조회"""
    try:
        with monitor._lock:
            status = monitor.get_current_status()
        return JSONResponse(content=status)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/next_step")
async def next_step():
    """다음 단계로 이동"""
    try:
        with monitor._lock:
            monitor.next_step()
        return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/prev_step")
async def prev_step():
    """이전 단계로 이동"""
    try:
        with monitor._lock:
            monitor.previous_step()
        return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset")
async def reset_recipe():
    """레시피 리셋"""
    try:
        with monitor._lock:
            monitor.reset()
        return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/pause_timer")
async def pause_timer():
    """타이머 일시정지/재개"""
    try:
        with monitor._lock:
            monitor.pause_timer()
        return {"success": True, "paused": monitor.timer_paused}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/start_timer")
async def start_timer():
    """타이머 시작"""
    try:
        with monitor._lock:
            monitor.start_step_timer()
        return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/video_feed")
async def video_feed():
    """비디오 스트리밍"""
    return StreamingResponse(
        monitor.generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.on_event("startup")
async def startup_event():
    """애플리케이션 시작 시 실행"""
    monitor.start_step_timer()
    logger.info("Cooking Monitor started!")

@app.on_event("shutdown")
async def shutdown_event():
    """애플리케이션 종료 시 정리"""
    monitor._is_running = False
    if monitor.camera:
        monitor.camera.release()

if __name__ == "__main__":
    import uvicorn
    
    # 필요한 디렉토리 생성
    os.makedirs("static", exist_ok=True)
    os.makedirs("templates", exist_ok=True)
    
    logger.info("Starting FastAPI Cooking Monitor...")
    logger.info("Open http://localhost:8000 in your browser")
    
    uvicorn.run(
        app, 
        host="127.0.0.1",  # localhost로 변경
        port=8000,
        log_level="info"
    )