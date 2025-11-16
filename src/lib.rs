use libc::{c_char, c_double, c_int};
use std::ffi::CStr;
use std::ptr;
use std::slice;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ffmpeg_sys_next as ffi;

#[derive(Debug, thiserror::Error)]
pub enum NipaError {
    #[error("FFmpeg error: {0}")]
    Ffmpeg(String),
    #[error("Invalid state: {0}")]
    InvalidState(String),
}

struct NipaPlayer {
    fmt_ctx: *mut ffi::AVFormatContext,
    codec_ctx: *mut ffi::AVCodecContext,
    sws_ctx: *mut ffi::SwsContext,
    frame: *mut ffi::AVFrame,
    packet: *mut ffi::AVPacket,
    video_stream: c_int,
    width: c_int,
    height: c_int,
    current_pts: f64,
    last_play_instant: Instant,
    paused: bool,
}

impl NipaPlayer {
    unsafe fn open(path: &str) -> Result<Self, NipaError> {
        if ffi::avformat_network_init() < 0 {
            return Err(NipaError::Ffmpeg("network init".into()));
        }

        let mut fmt_ctx = ffi::avformat_alloc_context();
        let c_path = std::ffi::CString::new(path).map_err(|_| NipaError::InvalidState("invalid path".into()))?;
        if ffi::avformat_open_input(&mut fmt_ctx, c_path.as_ptr(), ptr::null_mut(), ptr::null_mut()) < 0 {
            return Err(NipaError::Ffmpeg("open input".into()));
        }

        if ffi::avformat_find_stream_info(fmt_ctx, ptr::null_mut()) < 0 {
            ffi::avformat_close_input(&mut fmt_ctx);
            return Err(NipaError::Ffmpeg("stream info".into()));
        }

        let stream_index = ffi::av_find_best_stream(
            fmt_ctx,
            ffi::AVMediaType::AVMEDIA_TYPE_VIDEO,
            -1,
            -1,
            ptr::null_mut(),
            0,
        );
        if stream_index < 0 {
            ffi::avformat_close_input(&mut fmt_ctx);
            return Err(NipaError::InvalidState("no video stream".into()));
        }

        let video_stream = *(*fmt_ctx).streams.offset(stream_index as isize);
        let codec_params = (*video_stream).codecpar;
        let codec = ffi::avcodec_find_decoder((*codec_params).codec_id);
        if codec.is_null() {
            ffi::avformat_close_input(&mut fmt_ctx);
            return Err(NipaError::InvalidState("no decoder".into()));
        }

        let codec_ctx = ffi::avcodec_alloc_context3(codec);
        if codec_ctx.is_null() {
            ffi::avformat_close_input(&mut fmt_ctx);
            return Err(NipaError::Ffmpeg("alloc codec ctx".into()));
        }

        if ffi::avcodec_parameters_to_context(codec_ctx, codec_params) < 0 {
            ffi::avcodec_free_context(&mut (codec_ctx as *mut _));
            ffi::avformat_close_input(&mut fmt_ctx);
            return Err(NipaError::Ffmpeg("params to context".into()));
        }

        if ffi::avcodec_open2(codec_ctx, codec, ptr::null_mut()) < 0 {
            ffi::avcodec_free_context(&mut (codec_ctx as *mut _));
            ffi::avformat_close_input(&mut fmt_ctx);
            return Err(NipaError::Ffmpeg("open decoder".into()));
        }

        let frame = ffi::av_frame_alloc();
        let packet = ffi::av_packet_alloc();
        if frame.is_null() || packet.is_null() {
            ffi::av_frame_free(&mut (frame as *mut _));
            ffi::av_packet_free(&mut (packet as *mut _));
            ffi::avcodec_free_context(&mut (codec_ctx as *mut _));
            ffi::avformat_close_input(&mut fmt_ctx);
            return Err(NipaError::Ffmpeg("alloc frame/packet".into()));
        }

        let width = (*codec_ctx).width;
        let height = (*codec_ctx).height;

        let sws_ctx = ffi::sws_getContext(
            width,
            height,
            (*codec_ctx).pix_fmt,
            width,
            height,
            ffi::AVPixelFormat::AV_PIX_FMT_BGRA,
            ffi::SWS_BILINEAR,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null(),
        );
        if sws_ctx.is_null() {
            ffi::av_frame_free(&mut (frame as *mut _));
            ffi::av_packet_free(&mut (packet as *mut _));
            ffi::avcodec_free_context(&mut (codec_ctx as *mut _));
            ffi::avformat_close_input(&mut fmt_ctx);
            return Err(NipaError::Ffmpeg("alloc sws".into()));
        }

        Ok(Self {
            fmt_ctx,
            codec_ctx,
            sws_ctx,
            frame,
            packet,
            video_stream: stream_index,
            width,
            height,
            current_pts: 0.0,
            last_play_instant: Instant::now(),
            paused: true,
        })
    }

    unsafe fn decode_next_frame(&mut self, output: &mut [u8]) -> Result<bool, NipaError> {
        loop {
            let read = ffi::av_read_frame(self.fmt_ctx, self.packet);
            if read < 0 {
                return Ok(false);
            }

            if (*self.packet).stream_index == self.video_stream {
                let send = ffi::avcodec_send_packet(self.codec_ctx, self.packet);
                ffi::av_packet_unref(self.packet);
                if send < 0 {
                    return Err(NipaError::Ffmpeg("send packet".into()));
                }

                let receive = ffi::avcodec_receive_frame(self.codec_ctx, self.frame);
                if receive == -ffi::EAGAIN {
                    continue;
                } else if receive < 0 {
                    return Ok(false);
                }

                let stream = *(*self.fmt_ctx).streams.offset(self.video_stream as isize);
                let time_base = (*stream).time_base;
                self.current_pts = (*self.frame).pts as f64 * (time_base.num as f64 / time_base.den as f64);

                let mut dst_data = [ptr::null_mut(); 4];
                let mut dst_linesize = [0; 4];
                let fill = ffi::av_image_fill_arrays(
                    dst_data.as_mut_ptr(),
                    dst_linesize.as_mut_ptr(),
                    output.as_mut_ptr(),
                    ffi::AVPixelFormat::AV_PIX_FMT_BGRA,
                    self.width,
                    self.height,
                    1,
                );
                if fill < 0 {
                    return Err(NipaError::Ffmpeg("image fill".into()));
                }

                ffi::sws_scale(
                    self.sws_ctx,
                    (*self.frame).data.as_ptr() as *const *const u8,
                    (*self.frame).linesize.as_ptr(),
                    0,
                    self.height,
                    dst_data.as_mut_ptr(),
                    dst_linesize.as_mut_ptr(),
                );

                return Ok(true);
            } else {
                ffi::av_packet_unref(self.packet);
            }
        }
    }

    fn play(&mut self) {
        self.paused = false;
        self.last_play_instant = Instant::now();
    }

    fn pause(&mut self) {
        if !self.paused {
            let elapsed = self.last_play_instant.elapsed().as_secs_f64();
            self.current_pts += elapsed;
            self.paused = true;
        }
    }

    fn position(&self) -> f64 {
        if self.paused {
            self.current_pts
        } else {
            self.current_pts + self.last_play_instant.elapsed().as_secs_f64()
        }
    }
}

impl Drop for NipaPlayer {
    fn drop(&mut self) {
        unsafe {
            ffi::av_frame_free(&mut (self.frame as *mut _));
            ffi::av_packet_free(&mut (self.packet as *mut _));
            ffi::avcodec_free_context(&mut (self.codec_ctx as *mut _));
            ffi::avformat_close_input(&mut self.fmt_ctx);
            ffi::sws_freeContext(self.sws_ctx);
        }
    }
}

unsafe impl Send for NipaPlayer {}
unsafe impl Sync for NipaPlayer {}

lazy_static::lazy_static! {
    static ref PLAYER: Arc<Mutex<Option<NipaPlayer>>> = Arc::new(Mutex::new(None));
}

fn with_player<R>(f: impl FnOnce(&mut NipaPlayer) -> R) -> Option<R> {
    let mut guard = PLAYER.lock().ok()?;
    guard.as_mut().map(f)
}

#[no_mangle]
pub extern "C" fn nipa_init(path: *const c_char) -> c_int {
    if path.is_null() {
        return -1;
    }
    let c_str = unsafe { CStr::from_ptr(path) };
    let path_str = match c_str.to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    unsafe {
        match NipaPlayer::open(path_str) {
            Ok(player) => {
                let mut guard = PLAYER.lock().unwrap();
                *guard = Some(player);
                0
            }
            Err(_) => -1,
        }
    }
}

#[no_mangle]
pub extern "C" fn nipa_play() -> c_int {
    if with_player(|p| p.play()).is_some() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub extern "C" fn nipa_pause() -> c_int {
    if with_player(|p| p.pause()).is_some() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub extern "C" fn nipa_position() -> c_double {
    with_player(|p| p.position()).unwrap_or(-1.0)
}

#[no_mangle]
pub extern "C" fn nipa_decode_frame(buffer: *mut u8, buffer_len: usize) -> c_int {
    if buffer.is_null() {
        return -1;
    }
    let result = with_player(|player| {
        let expected = (player.width * player.height * 4) as usize;
        if buffer_len < expected {
            return -1;
        }
        let slice = unsafe { slice::from_raw_parts_mut(buffer, expected) };
        match unsafe { player.decode_next_frame(slice) } {
            Ok(true) => expected as c_int,
            Ok(false) => 0,
            Err(_) => -1,
        }
    });
    result.unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn nipa_video_width() -> c_int {
    with_player(|p| p.width).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn nipa_video_height() -> c_int {
    with_player(|p| p.height).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn nipa_shutdown() {
    let mut guard = PLAYER.lock().unwrap();
    *guard = None;
}
