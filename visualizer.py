import numpy as np
import pygame
import torch

class Visualizer:
    def __init__(self):
        pygame.init() 
        self.first_render = True

    def _parse_frame_grid(self, frame_grid):
        self.rows = len(frame_grid)
        self.cols = max(len(row) for row in frame_grid)
        all_frames = [frame for row in frame_grid for frame in row]
        self.max_frame_h = max(frame.shape[1] for frame in all_frames)
        self.max_frame_w = max(frame.shape[2] for frame in all_frames)
        self.screen = pygame.display.set_mode((self.cols * self.max_frame_w, self.rows * self.max_frame_h))
    
    def _to_img(self, frame_tensor):
        c, h, w = frame_tensor.shape
        if c==3:
            img = frame_tensor.detach().cpu().numpy()
        else:
            # img = frame_tensor.mean(dim=0, keepdim=True).repeat(3, 1, 1).detach().cpu().numpy()
            img = frame_tensor.max(dim=0, keepdim=True)[0].repeat(3, 1, 1).detach().cpu().numpy()
        img = (img * 255).astype(np.uint8)
        return img

    def _pad_image(self, img):
        c, h, w = img.shape
        padded = np.zeros((c, self.max_frame_h, self.max_frame_w), dtype=np.uint8)
        padded[:, :h, :w] = img
        return padded

    def render(self, frame_grid):
        if self.first_render:
            self._parse_frame_grid(frame_grid)
            self.first_render = False
        self.screen.fill((0, 0, 0))
        for r, row in enumerate(frame_grid):
            for c, tensor in enumerate(row):
                img = self._to_img(tensor)
                img = self._pad_image(img)
                img = np.transpose(img, (2, 1, 0))
                
                surf = pygame.surfarray.make_surface(img)
                self.screen.blit(surf, (c * self.max_frame_w, r * self.max_frame_h))
                
        pygame.display.flip()

    def get_keys(self):
        pressed = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pressed.append("q") # Safely handle the window 'X' button
            elif event.type == pygame.KEYDOWN:
                pressed.append(pygame.key.name(event.key))
        return pressed

if __name__ == "__main__":
    import torch
    from cameraStream import CameraStream  # Adjust import based on your filename

    cam = CameraStream(width=640, height=480)

    vis = Visualizer()

    while True:
        # 1. Fetch live tensor from camera
        live_frame = cam.get_frame()
        
        # 2. Update grid with the new frame
        grid = [[live_frame, live_frame], [live_frame]]
        
        # 3. Render
        vis.render(grid)
        
        # 4. Handle input / Exit
        keys = vis.get_keys()
        print(keys)
        if "q" in keys:
            break
            
    cam.release()
