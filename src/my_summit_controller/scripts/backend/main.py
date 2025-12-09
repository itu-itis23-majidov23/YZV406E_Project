#!/usr/bin/env python3
"""
Backend server for Summit XL garbage collection robot control
"""
import rospy
from flask import Flask, request, jsonify
from flask_cors import CORS
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, Image
from cv_bridge import CvBridge
import threading
import math
import cv2
import base64
import numpy as np

app = Flask(__name__)
CORS(app)

class RobotController:
    def __init__(self):
        rospy.init_node('robot_control_backend', anonymous=True)
        
        # Publishers
        self.cmd_vel_pub = rospy.Publisher('/robot/cmd_vel', Twist, queue_size=10)
        
        # Subscribers
        self.odom_sub = rospy.Subscriber('/robot/odom', Odometry, self.odom_callback)
        self.laser_sub = rospy.Subscriber('/robot/front_laser/scan', LaserScan, self.laser_callback)
        
        # Camera subscriber - dynamic
        self.current_camera_topic = '/robot/front_rgbd_camera/rgb/image_raw'
        self.camera_sub = None
        self.set_camera_topic(self.current_camera_topic)
        
        # CV Bridge for image conversion
        self.bridge = CvBridge()
        self.latest_image = None
        self.detection_enabled = False
        self.detected_objects = 0
        
        # State variables
        self.current_position = {'x': 0.0, 'y': 0.0, 'theta': 0.0}
        self.home_position = {'x': 0.0, 'y': 0.0, 'theta': 0.0}
        self.robot_state = 'idle'  # idle, moving, searching, returning
        self.obstacle_detected = False
        self.selected_algorithm = 'dijkstra'
        
        # Control flags
        self.running = True
        
    def odom_callback(self, msg):
        """Update robot position from odometry"""
        self.current_position['x'] = msg.pose.pose.position.x
        self.current_position['y'] = msg.pose.pose.position.y
        
        # Convert quaternion to euler angle
        orientation = msg.pose.pose.orientation
        siny_cosp = 2 * (orientation.w * orientation.z + orientation.x * orientation.y)
        cosy_cosp = 1 - 2 * (orientation.y * orientation.y + orientation.z * orientation.z)
        self.current_position['theta'] = math.atan2(siny_cosp, cosy_cosp)
    
    def laser_callback(self, msg):
        """Check for obstacles using laser scan"""
        min_distance = min(msg.ranges)
        self.obstacle_detected = min_distance < 0.5  # 50cm threshold
    
    def camera_callback(self, msg):
        """Process camera images"""
        try:
            # Convert ROS Image to OpenCV format
            # Handle both RGB and depth images
            if 'depth' in self.current_camera_topic:
                # Depth images are usually 16-bit or 32-bit
                cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                # Normalize depth image for visualization
                cv_image = cv2.normalize(cv_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                cv_image = cv2.applyColorMap(cv_image, cv2.COLORMAP_JET)
            else:
                # RGB images
                cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # If detection is enabled, run object detection
            if self.detection_enabled and 'depth' not in self.current_camera_topic:
                # TODO: Add actual detection logic here
                # For now, just store the image
                self.detected_objects = 0  # Placeholder
            
            self.latest_image = cv_image
        except Exception as e:
            rospy.logerr(f"Error processing camera image: {e}")
    
    def set_camera_topic(self, topic):
        """Change the camera topic subscription"""
        # Unsubscribe from old topic
        if self.camera_sub is not None:
            self.camera_sub.unregister()
        
        # Subscribe to new topic
        self.current_camera_topic = topic
        self.camera_sub = rospy.Subscriber(topic, Image, self.camera_callback)
        rospy.loginfo(f"Switched to camera topic: {topic}")
    
    def move_robot(self, linear_x, angular_z):
        """Send velocity command to robot"""
        twist = Twist()
        twist.linear.x = linear_x
        twist.angular.z = angular_z
        self.cmd_vel_pub.publish(twist)
    
    def stop_robot(self):
        """Stop the robot"""
        self.move_robot(0.0, 0.0)
        self.robot_state = 'idle'
    
    def set_home_position(self):
        """Set current position as home"""
        self.home_position = self.current_position.copy()
    
    def get_status(self):
        """Get robot status"""
        return {
            'position': self.current_position,
            'home_position': self.home_position,
            'state': self.robot_state,
            'obstacle_detected': self.obstacle_detected,
            'algorithm': self.selected_algorithm
        }
    
    def get_camera_frame(self):
        """Get latest camera frame as base64 encoded JPEG"""
        if self.latest_image is None:
            return None
        
        try:
            # Encode image as JPEG
            _, buffer = cv2.imencode('.jpg', self.latest_image)
            # Convert to base64
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            return img_base64
        except Exception as e:
            rospy.logerr(f"Error encoding camera frame: {e}")
            return None

# Initialize robot controller
robot = RobotController()

# API Endpoints
@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current robot status"""
    return jsonify(robot.get_status())

@app.route('/api/move', methods=['POST'])
def move():
    """Move robot with given velocities"""
    data = request.json
    linear = data.get('linear', 0.0)
    angular = data.get('angular', 0.0)
    
    robot.move_robot(linear, angular)
    robot.robot_state = 'moving'
    
    return jsonify({'status': 'success', 'message': 'Robot moving'})

@app.route('/api/stop', methods=['POST'])
def stop():
    """Stop the robot"""
    robot.stop_robot()
    return jsonify({'status': 'success', 'message': 'Robot stopped'})

@app.route('/api/search-garbage', methods=['POST'])
def search_garbage():
    """Start garbage search mode"""
    robot.robot_state = 'searching'
    # TODO: Implement garbage search algorithm
    return jsonify({'status': 'success', 'message': 'Searching for garbage'})

@app.route('/api/return-home', methods=['POST'])
def return_home():
    """Return robot to home position"""
    robot.robot_state = 'returning'
    # TODO: Implement path planning to home
    return jsonify({'status': 'success', 'message': 'Returning home'})

@app.route('/api/set-home', methods=['POST'])
def set_home():
    """Set current position as home"""
    robot.set_home_position()
    return jsonify({'status': 'success', 'message': 'Home position set'})

@app.route('/api/set-algorithm', methods=['POST'])
def set_algorithm():
    """Set path planning algorithm"""
    data = request.json
    algorithm = data.get('algorithm', 'dijkstra')
    
    if algorithm in ['dijkstra', 'astar', 'rrt', 'prm']:
        robot.selected_algorithm = algorithm
        return jsonify({'status': 'success', 'algorithm': algorithm})
    else:
        return jsonify({'status': 'error', 'message': 'Invalid algorithm'}), 400

@app.route('/api/camera-feed', methods=['GET'])
def camera_feed():
    """Get current camera frame"""
    img_base64 = robot.get_camera_frame()
    
    if img_base64:
        return jsonify({
            'status': 'success',
            'image': img_base64,
            'detections': robot.detected_objects
        })
    else:
        return jsonify({
            'status': 'error',
            'message': 'No camera frame available',
            'image': None,
            'detections': 0
        })

@app.route('/api/toggle-detection', methods=['POST'])
def toggle_detection():
    """Toggle object detection on/off"""
    data = request.json
    enabled = data.get('enabled', False)
    
    robot.detection_enabled = enabled
    return jsonify({
        'status': 'success',
        'detection_enabled': enabled
    })

@app.route('/api/set-camera', methods=['POST'])
def set_camera():
    """Set active camera topic"""
    data = request.json
    topic = data.get('topic', '/robot/front_rgbd_camera/rgb/image_raw')
    
    try:
        robot.set_camera_topic(topic)
        return jsonify({
            'status': 'success',
            'camera_topic': topic
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/available-cameras', methods=['GET'])
def available_cameras():
    """Get list of available camera topics"""
    cameras = [
        {
            'topic': '/robot/front_rgbd_camera/rgb/image_raw',
            'name': 'Front RGBD Camera (RGB)',
            'type': 'rgb'
        },
        {
            'topic': '/robot/front_rgbd_camera/depth/image_raw',
            'name': 'Front RGBD Camera (Depth)',
            'type': 'depth'
        },
        {
            'topic': '/robot/robot_front_ptz_camera/image_raw',
            'name': 'Front PTZ Camera',
            'type': 'rgb'
        },
        {
            'topic': '/robot/robot/wrist_rgbd_camera/rgb/image_raw',
            'name': 'Wrist RGBD Camera',
            'type': 'rgb'
        }
    ]
    return jsonify({
        'status': 'success',
        'cameras': cameras,
        'current': robot.current_camera_topic
    })

def run_flask():
    """Run Flask server in a separate thread"""
    app.run(host='0.0.0.0', port=5000, debug=False)

if __name__ == '__main__':
    # Start Flask server in separate thread
    flask_thread = threading.Thread(target=run_flask)
    flask_thread.daemon = True
    flask_thread.start()
    
    rospy.loginfo("Robot control backend started on port 5000")
    
    # Keep ROS node running
    rospy.spin()
