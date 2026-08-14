from arena_api.system import system
from arena_api._device import Device
from arena_api.buffer import _Buffer
from arena_api.enums import PixelFormat

import time

import numpy as np


def create_devices_with_tries(try_count=3, try_interval=2):
    '''
    This function waits for the user to connect a device before raising
            an exception
    '''
    tries = 0
    while tries < try_count:
        devices = system.create_device()
        if not devices:
            print(
                f'\tTry {tries+1} of {try_count}: waiting for {try_interval} '
                f'secs for a device to be connected!')
            for sec_count in range(try_interval):
                time.sleep(1)
                print(f'\t{sec_count + 1} seconds passed ',
                      '.' * sec_count, end='\r')
            tries += 1
        else:
            print(f'\tCreated {len(devices)} device(s)')
            return devices
    else:
        raise Exception(
            '\tNo device found! Please connect a device and run the example again.')


class LucidCamera:
    BUFFER_COUNT = 1
    pixel_format = PixelFormat.PolarizedAngles_0d_45d_90d_135d_Mono8

    def __init__(self):
        devices = create_devices_with_tries()
        self.device: Device = system.select_device(devices)
        self.image = np.zeros((1, 1))

        nodemap = self.device.nodemap
        nodemap.get_node("AcquisitionMode").value = "Continuous"
        nodes = self.device.nodemap.get_node(
            ['Width', 'Height', 'PixelFormat'])
        # nodes['Width'].value = nodes['Width'].max
        # nodes['Height'].value = nodes['Height'].max
        nodes['Width'].value = 512
        nodes['Height'].value = 512
        nodes['PixelFormat'].value = "PolarizedAngles_0d_45d_90d_135d_Mono8"

        tl_stream_nodemap = self.device.tl_stream_nodemap
        tl_stream_nodemap["StreamBufferHandlingMode"].value = "NewestOnly"
        tl_stream_nodemap['StreamAutoNegotiatePacketSize'].value = True
        tl_stream_nodemap['StreamPacketResendEnable'].value = True
        nodemap['AcquisitionFrameRateEnable'].value = True
        nodemap['AcquisitionFrameRate'].value = 40.0

    def start(self):
        self.device.start_stream(self.BUFFER_COUNT)

    def get_image(self):
        buffer: _Buffer = self.device.get_buffer()
        frame_id = buffer.frame_id
        raw_img = np.ctypeslib.as_array(
            buffer.pdata, (buffer.height, buffer.width*4))
        superpixel_2d = np.empty(
            (buffer.height * 2, buffer.width * 2), dtype=np.uint8)
        superpixel_2d[1::2, 1::2] = raw_img[:, 0::4]
        superpixel_2d[0::2, 1::2] = raw_img[:, 1::4]
        superpixel_2d[0::2, 0::2] = raw_img[:, 2::4]
        superpixel_2d[1::2, 0::2] = raw_img[:, 3::4]

        # superpixel_2d[0::2, 0::2] = raw_img[:, 0::4]
        # superpixel_2d[0::2, 1::2] = raw_img[:, 1::4]
        # superpixel_2d[1::2, 0::2] = raw_img[:, 2::4]
        # superpixel_2d[1::2, 1::2] = raw_img[:, 3::4]

        self.image = superpixel_2d

        # imgs = np.hstack([raw_img[:, i::4] for i in range(4)])
        self.device.requeue_buffer(buffer)
        return frame_id, superpixel_2d

    def close(self):
        self.device.stop_stream()
        import cv2
        cv2.imwrite('test.tiff', self.image)
        system.destroy_device()


if __name__ == "__main__":
    camera = LucidCamera()
    camera.start()
    # _, imgs = camera.get_image()
    camera.close()
