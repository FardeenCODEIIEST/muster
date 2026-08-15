#include <fcntl.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>

#include "muster/runner.hpp"

namespace muster::runner {

void Pty::close_all() {
  if (master >= 0) ::close(master);
  if (slave >= 0) ::close(slave);
  master = slave = -1;
}

// Opens a PTY pair using the POSIX primitives directly, which avoids linking
// libutil for openpty(). grantpt/unlockpt/ptsname are all in libc.
bool open_pty(Pty* out, std::string* err) {
  auto fail = [&](const char* what) {
    if (err) *err = std::string(what) + ": " + std::strerror(errno);
    return false;
  };

  // O_NONBLOCK on the master is load-bearing, not a nicety. The daemon drains
  // this fd in a loop until EAGAIN, and on a blocking fd that read simply
  // sleeps once the buffer is empty — parking the single-threaded event loop
  // inside read() until the job happens to print again. Every job that writes
  // anything at all would freeze scheduling, RPC and the dashboard between its
  // own output lines. The slave stays blocking: it is the child's stdio.
  const int master = ::open("/dev/ptmx", O_RDWR | O_NOCTTY | O_CLOEXEC | O_NONBLOCK);
  if (master < 0) return fail("open /dev/ptmx");
  if (grantpt(master) != 0) {
    ::close(master);
    return fail("grantpt");
  }
  if (unlockpt(master) != 0) {
    ::close(master);
    return fail("unlockpt");
  }
  const char* name = ptsname(master);
  if (!name) {
    ::close(master);
    return fail("ptsname");
  }
  // The slave is intentionally NOT close-on-exec: the child dups it onto its
  // standard descriptors before exec.
  const int slave = ::open(name, O_RDWR | O_NOCTTY);
  if (slave < 0) {
    ::close(master);
    return fail("open pty slave");
  }
  out->master = master;
  out->slave = slave;
  return true;
}

void set_winsize(int fd, int rows, int cols) {
  if (fd < 0 || rows <= 0 || cols <= 0) return;
  struct winsize ws{};
  ws.ws_row = static_cast<unsigned short>(rows);
  ws.ws_col = static_cast<unsigned short>(cols);
  ioctl(fd, TIOCSWINSZ, &ws);
}

}  // namespace muster::runner
