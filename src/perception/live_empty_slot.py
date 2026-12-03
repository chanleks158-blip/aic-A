"""在官方摄像头画面里用地面白线和真实尺寸寻找空车位。"""
import math

import cv2
import numpy as np


def visible_empty_slots(image, camera, pose):
    x, y, yaw = pose
    h, w = image.shape[:2]
    k = camera.intrinsic_matrix
    if len(k) < 9 or camera.position.z < 0.4:
        return []
    height = camera.position.z
    fx, fy = k[0]*w/camera.image_width, k[4]*h/camera.image_height
    u0, v0 = k[2]*w/camera.image_width, k[5]*h/camera.image_height
    if abs(camera.orientation.ori_y)>3 or abs(camera.orientation.ori_x)>3:
        return []
    scale = 12  # 每米12像素
    depth_limit, half_width = 26, 12
    rows, cols = depth_limit*scale, 2*half_width*scale
    topdown = np.float32([[0,0],[cols-1,0],[cols-1,rows-1],[0,rows-1]])
    pixels = []
    for u,v in topdown:
        depth = depth_limit + 2 - v/scale
        right = u/scale - half_width
        pixels.append((u0+fx*right/depth,v0+fy*height/depth))
    matrix = cv2.getPerspectiveTransform(np.float32(pixels),topdown)
    bird = cv2.warpPerspective(image,matrix,(cols,rows))
    hsv=cv2.cvtColor(bird,cv2.COLOR_BGR2HSV)
    white=cv2.inRange(hsv,(0,0,190),(180,56,255))
    white=cv2.morphologyEx(white,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours=cv2.findContours(white,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    cx=x+camera.position.x*math.cos(yaw)-camera.position.y*math.sin(yaw)
    cy=y+camera.position.x*math.sin(yaw)+camera.position.y*math.cos(yaw)
    heading=yaw-math.radians(camera.orientation.ori_z)
    def world(pixel):
        right=pixel[0]/scale-half_width
        depth=depth_limit+2-pixel[1]/scale
        return (cx+depth*math.cos(heading)+right*math.sin(heading),
                cy+depth*math.sin(heading)-right*math.cos(heading))
    candidates=[]
    for contour in contours:
        outline=cv2.approxPolyDP(contour,0.035*cv2.arcLength(contour,True),True)
        if len(outline)!=4 or not cv2.isContourConvex(outline):
            continue
        center, dims, angle=cv2.minAreaRect(contour)
        short,long=sorted(d/scale for d in dims)
        if not (1.95<short<4.0 and 4.05<long<7.7):
            continue
        if cv2.contourArea(contour)<0.78*dims[0]*dims[1]:
            continue
        inner=np.zeros((rows,cols),np.uint8)
        cv2.fillConvexPoly(inner,np.int32(np.asarray(center)+(outline[:,0]-center)*0.70),255)
        interior=hsv[inner>0]
        if not len(interior) or np.mean((interior[:,1]>125)|(interior[:,2]<50))>0.10:
            continue
        corners=cv2.boxPoints((center,dims,angle))
        short_edges=sorted(range(4),key=lambda i:np.linalg.norm(corners[i]-corners[(i+1)%4]))[:2]
        a,b=(world((corners[i]+corners[(i+1)%4])/2) for i in short_edges)
        direction=math.atan2(b[1]-a[1],b[0]-a[0])
        candidates.append((world(center),direction,long))
    return candidates
