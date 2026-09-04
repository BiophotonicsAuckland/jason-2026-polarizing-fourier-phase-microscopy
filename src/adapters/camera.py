from arena_api.system import system
from arena_api._device import Device
from arena_api.buffer import _Buffer
from arena_api.enums import PixelFormat
import numpy as np

import time

from core.config import AppConfigManager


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

        nodemap = self.device.nodemap
        nodemap.get_node("AcquisitionMode").value = "Continuous"
        nodes = self.device.nodemap.get_node(
            ['OffsetX', 'OffsetY', 'ExposureAuto', 'GainAuto'])

        nodemap['ExposureAuto'].value = 'Off'
        nodemap['GainAuto'].value = 'Off'
        nodes['OffsetX'].value = 0
        nodes['OffsetY'].value = 0

        tl_stream_nodemap = self.device.tl_stream_nodemap
        tl_stream_nodemap["StreamBufferHandlingMode"].value = "NewestOnly"
        tl_stream_nodemap['StreamAutoNegotiatePacketSize'].value = True
        tl_stream_nodemap['StreamPacketResendEnable'].value = True

        self.configure()

    def configure(self):
        camera_config = AppConfigManager.config.image_acquisition.camera

        nodemap = self.device.nodemap
        nodes = nodemap.get_node(
            ['Width', 'Height', 'OffsetX', 'OffsetY', 'PixelFormat', 'ExposureTime'])

        nodes['Width'].value = camera_config.width
        nodes['Height'].value = camera_config.height
        nodes['OffsetX'].value = camera_config.offset_x
        nodes['OffsetY'].value = camera_config.offset_y

        # nodes['PixelFormat'].value = "PolarizedAngles_0d_45d_90d_135d_Mono8"
        # nodes['PixelFormat'].value = f"Polarize{camera_config.pixel_format}"
        nodes['PixelFormat'].value = f"PolarizedAolp_{camera_config.pixel_format}"
        nodemap['AcquisitionFrameRateEnable'].value = True
        nodemap['AcquisitionFrameRate'].value = camera_config.acquisition_frame_rate
        nodemap['ExposureTime'].value = camera_config.exposure_time

    def open(self):
        self.device.start_stream(self.BUFFER_COUNT)

    def get_image_data(self, timeout=2000):
        try:
            buffer: _Buffer = self.device.get_buffer(timeout=timeout)
        except Exception as e:
            print(e)
            return None, 0

        frame_id = buffer.frame_id
        superpixel_2d = np.ctypeslib.as_array(
            buffer.pdata, (buffer.height, buffer.width))
        # raw_img = np.ctypeslib.as_array(
        #     buffer.pdata, (buffer.height, buffer.width*4))
        # superpixel_2d = np.empty(
        #     (buffer.height * 2, buffer.width * 2), dtype=np.uint8)
        # superpixel_2d[1::2, 1::2] = raw_img[:, 0::4]
        # superpixel_2d[0::2, 1::2] = raw_img[:, 1::4]
        # superpixel_2d[0::2, 0::2] = raw_img[:, 2::4]
        # superpixel_2d[1::2, 0::2] = raw_img[:, 3::4]

        # imgs = np.hstack([raw_img[:, i::4] for i in range(4)])
        self.device.requeue_buffer(buffer)
        return superpixel_2d, frame_id

    def close(self):
        self.device.stop_stream()
        system.destroy_device()


if __name__ == "__main__":
    camera = LucidCamera()
    camera.open()
    # _, imgs = camera.get_image_data()
    camera.close()
