# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WAV FILES (scipy.io.wavfile's read and write), by the public description of the format (IBM and Microsoft, Multimedia Programming
Interface and Data Specifications 1.0, 1991; EBU Tech 3306 for RF64).

THE FILE. RIFF (numbers with the least byte first), RIFX (the greatest first) or RF64 (64-bit sizes in a `ds64` chunk), the word
WAVE, then chunks of a four-letter name, a size and that many bytes, padded to an even count: `fmt ` says the format, the channels,
the rate and the bits of a sample; `data` holds the samples, a channel after another. Other chunks before
it are passed over, with a WavFileWarning but for `ds64`, `fact`, `LIST`, `JUNK` and `Fake`, whose meaning is known; what stands
behind the samples is not looked at.

THE SAMPLES. Integers of 1 to 64 bits and floats of 32 or 64 are read, each in the smallest integer type that holds its bytes, its
bits at the top as the file has them (a 24-bit sample is the upper three bytes of an int32); one byte is unsigned. A file with
fewer bytes than it states is read to its last whole block, with a WavFileWarning. A compressed file (mu-law, A-law, ADPCM) is refused.

One pass over the samples across the host's cores. No state."""
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, FN_U8, FnArray, fn_item_bytes, fn_lent
from core.host_column import host_items
from core.member_dtypes import MEMBER_I16
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_WAV_FILE
from core.result_array import result_shaped
from formats.formats_io import mi_append_u16, mi_append_u32, mi_u16, mi_u32, mi_u64
from formats.io_words import IoAnswer
from formats.text_parts import io_text

comptime _PCM = 1
comptime _FLOAT = 3
comptime _EXTENSIBLE = 0xFFFE
comptime _SIZE_MOST = 0xFFFFFFFF
#: the samples of one task
comptime _PART = 1 << 16


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.io.wavfile.read: " + text)


def _warn(mut answer: IoAnswer, var text: String):
    """SciPy's WavFileWarning, once for the same words."""
    if len(answer.notices) > 0 and answer.notices[len(answer.notices) - 1] == text:
        return
    answer.notices.append(text^)
    answer.categories.append(MEMBER_NOTICE_CATEGORY_WAV_FILE)


struct _Format(Movable):
    """The `fmt ` chunk: the format's number, the channels, the rate, a block's bytes (one sample of every channel) and a sample's
    bits."""
    var tag: Int
    var channels: Int
    var rate: Int
    var block: Int
    var bits: Int

    def __init__(out self, data: List[UInt8], at: Int, size: Int, big: Bool) raises:
        if size < 16:
            raise _refused("Binary structure of wave file is not compliant")
        self.tag = mi_u16(data, at, big)
        self.channels = mi_u16(data, at + 2, big)
        self.rate = mi_u32(data, at + 4, big)
        self.block = mi_u16(data, at + 12, big)
        self.bits = mi_u16(data, at + 14, big)
        if self.tag == _EXTENSIBLE and size >= 26:
            self.tag = mi_u16(data, at + 24, big)  # the first word of the subformat
        if self.tag != _PCM and self.tag != _FLOAT:
            raise _refused("Unknown wave file format: " + String(self.tag) + ". Supported formats: PCM, IEEE_FLOAT")
        if self.channels < 1 or self.block < 1 or self.block % self.channels != 0:
            raise _refused("a block of " + String(self.block) + " bytes does not hold " + String(self.channels) + " channels")
        var item = self.block // self.channels
        if self.tag == _FLOAT:
            if self.bits != 32 and self.bits != 64:
                raise _refused("Unsupported bit depth: the WAV file has " + String(self.bits) + "-bit floating-point data.")
            if item * 8 != self.bits:
                raise _refused("a sample of " + String(self.bits) + " bits in " + String(item) + " bytes")
        elif self.bits < 1 or self.bits > 64 or item * 8 < self.bits or item > 8:
            raise _refused("Unsupported bit depth: the WAV file has " + String(self.bits) + "-bit integer data.")


def _dtype_of(format: _Format) -> Int:
    """The answer's dtype."""
    var item = format.block // format.channels
    if format.tag == _FLOAT:
        return FN_F32 if format.bits == 32 else FN_F64
    if item == 1:
        return FN_U8
    if item == 2:
        return MEMBER_I16
    return FN_I32 if item <= 4 else FN_I64


def _samples(mut answer: IoAnswer, data: List[UInt8], at: Int, size: Int, format: _Format, big: Bool) raises:
    """The field `data`: the samples of the chunk's whole blocks."""
    var channels = format.channels
    var blocks = size // format.block
    var count = blocks * channels
    var item = format.block // channels
    var dtype = _dtype_of(format)
    var wide = fn_item_bytes(dtype)
    var got = List[UInt8](length=max(count * wide, 8), fill=UInt8(0))

    def part(t: Int) {mut got, imm data, imm at, imm count, imm item, imm wide, imm big}:
        for i in range(t * _PART, min((t + 1) * _PART, count)):  # this part's samples
            for b in range(item):  # small-loop(a sample's bytes, its greatest at the top)
                got[i * wide + wide - 1 - b] = data[at + i * item + (b if big else item - 1 - b)]

    host_items(part, (count + _PART - 1) // _PART, count * item)
    var shape: List[Int] = [blocks]
    if channels > 1:
        shape.append(channels)
    answer.put(result_shaped(String("data"), dtype, shape, got^))


def wave_read(mut answer: IoAnswer, data: List[UInt8]) raises:
    """read: `rate` and `data`."""
    var stop = len(data)
    if stop < 12:
        raise _refused("the file has " + String(stop) + " bytes, fewer than a header")
    var name = io_text(data, 0, 4)
    if name != "RIFF" and name != "RIFX" and name != "RF64":
        raise _refused("File format '" + name + "' not understood. Only 'RIFF', 'RIFX', and 'RF64' supported.")
    var big = name == "RIFX"
    var form = io_text(data, 8, 12)
    if form != "WAVE":
        raise _refused("Not a WAV file. RIFF form type is '" + form + "'.")
    var at = 12
    var long_size = -1
    var formats = List[_Format]()
    while at + 8 <= stop:  # small-loop(the file's chunks)
        var chunk = io_text(data, at, at + 4)
        var size = mi_u32(data, at + 4, big)
        at += 8
        if chunk == "ds64" and at + 24 <= stop:
            long_size = Int(mi_u64(data, at + 8, False))
        elif chunk == "fmt ":
            if at + size > stop:
                raise _refused("Unexpected end of file.")
            formats.clear()
            formats.append(_Format(data, at, size, big))
        elif chunk == "data":
            if len(formats) == 0:
                raise _refused("No fmt chunk before data")
            if size == _SIZE_MOST and long_size >= 0:
                size = long_size
            if size > stop - at:
                _warn(answer, "Reached EOF prematurely; the data chunk states " + String(size) + " bytes and the file has " + String(stop - at))
            answer.whole("rate", formats[0].rate)
            _samples(answer, data, at, min(size, stop - at), formats[0], big)
            return
        elif chunk != "fact" and chunk != "LIST" and chunk != "JUNK" and chunk != "Fake":
            _warn(answer, "Chunk (non-data) not understood, skipping it.")
        at += size + (size & 1)
    raise _refused("Unexpected end of file: it has no data chunk")


def wave_write(rate: Int, x: FnArray) raises -> List[UInt8]:
    """write's bytes: SciPy's, with the `fact` chunk of a float file."""
    var item = fn_item_bytes(x.dtype)
    var real = x.dtype == FN_F32 or x.dtype == FN_F64
    if not real and x.dtype != FN_U8 and x.dtype != MEMBER_I16 and x.dtype != FN_I32 and x.dtype != FN_I64:
        raise Error("ValueError: mojolearn.io.wavfile.write: Unsupported data type: float32, float64, uint8, int16, int32 and "
                    + "int64 samples are written, got dtype code " + String(x.dtype))
    if x.rank() != 1 and x.rank() != 2:
        raise Error("ValueError: mojolearn.io.wavfile.write: data is a line of samples or (samples, channels), got "
                    + String(x.rank()) + " dimensions")
    var channels = x.dims[1] if x.rank() == 2 else 1
    var bytes = x.count() * item
    if channels < 1 or channels * item > 65535:
        raise Error("ValueError: mojolearn.io.wavfile.write: " + String(channels) + " channels")
    if rate < 0 or rate * channels * item > _SIZE_MOST:
        raise Error("ValueError: mojolearn.io.wavfile.write: a rate of " + String(rate) + " does not fit the header")
    var head = List[UInt8](capacity=64)
    head.extend(String("RIFF").as_bytes())
    var after = 4 + 8 + (18 if real else 16) + (12 if real else 0) + 8 + bytes  # what follows the size
    if after > _SIZE_MOST:
        raise Error("ValueError: mojolearn.io.wavfile.write: " + String(bytes) + " bytes of samples do not fit a RIFF file of 4 "
                    + "GiB; write them in parts")
    mi_append_u32(head, after)
    head.extend(String("WAVEfmt ").as_bytes())
    mi_append_u32(head, 18 if real else 16)
    mi_append_u16(head, _FLOAT if real else _PCM)
    mi_append_u16(head, channels)
    mi_append_u32(head, rate)
    mi_append_u32(head, rate * item * channels)
    mi_append_u16(head, item * channels)
    mi_append_u16(head, 8 * item)
    if real:
        mi_append_u16(head, 0)
        head.extend(String("fact").as_bytes())
        mi_append_u32(head, 4)
        mi_append_u32(head, x.dims[0])
    head.extend(String("data").as_bytes())
    mi_append_u32(head, bytes)
    head.reserve(len(head) + bytes)
    head.extend(fn_lent[DType.uint8](x.address, bytes))
    return head^
