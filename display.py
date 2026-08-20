import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
import numpy as np

from src.adapters.camera import LucidCamera

plt.ion()
fig, ax = plt.subplots()

frame_shape = (1024, 1024)
current_frame = np.zeros(frame_shape, dtype=np.uint8)

# Initialize image display
im_display = ax.imshow(current_frame, cmap="gray", vmin=0, vmax=255)
ax.set_title("Continuous Image Stream")

camera = LucidCamera()
camera.open()

# Prepare background for blitting
fig.canvas.draw()
background = fig.canvas.copy_from_bbox(ax.bbox)

try:
    while plt.fignum_exists(fig.number):
        _, frame = camera.get_image_data()

        # Update image data
        im_display.set_data(frame)

        # Restore background and blit only the image region
        # fig.canvas.restore_region(background)
        # ax.draw_artist(im_display)
        # fig.canvas.blit(ax.bbox)

        # Process GUI events without blocking
        fig.canvas.flush_events()

except KeyboardInterrupt:
    print("Stream stopped by user.")
finally:
    camera.close()