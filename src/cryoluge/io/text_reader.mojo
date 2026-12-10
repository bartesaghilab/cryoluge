
trait TextReader:

    def read_line(mut self) raises -> Optional[String]: ...


struct Newlines:

    comptime LineFeed = 0x0a
    comptime CarriageReturn = 0x0d

    @staticmethod
    def is_newline(b: Byte) -> Bool:
        return b == Self.LineFeed or b == Self.CarriageReturn

    @staticmethod
    def newline_length(buf: Span[Byte,_], var pos: Int, out bytes_matched: Optional[Int]):

        bytes_matched = None

        # look at the next byte, if any
        if pos >= len(buf):
            return
        var b1 = buf[pos]
        if not Self.is_newline(b1):
            return

        # matched one byte
        bytes_matched = 1

        # look for a second, if any
        pos += 1
        if pos >= len(buf):
            return
        var b2 = buf[pos]
        if not Self.extends_newline(b1, b2):
            return

        # matched a second byte
        bytes_matched = 2

    @staticmethod
    def extends_newline(b1: Byte, b2: Byte) -> Bool:
        return Self.is_newline(b2) and b2 != b1
