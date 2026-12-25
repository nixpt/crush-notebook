//! Drives the real kernel binary over its stdio MCP stream: nothing a cell (or
//! a process the kernel starts) does may read that stream.
#![cfg(unix)]

use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

use serde_json::{json, Value};

struct Kernel {
    child: Child,
    stdin: ChildStdin,
    responses: Receiver<String>,
    next_id: u64,
}

impl Kernel {
    fn start(squad_msg: &str) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_crush-notebook-kernel"))
            .env("CRUSH_NOTEBOOK_SQUAD_MSG", squad_msg)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("start the kernel");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let (sender, responses) = channel();
        std::thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            stdin,
            responses,
            next_id: 0,
        }
    }

    /// Call one tool and return the text of its response.
    fn call(&mut self, tool: &str, arguments: Value) -> String {
        self.next_id += 1;
        let request = json!({"jsonrpc":"2.0","id":self.next_id,"method":"tools/call",
            "params":{"name":tool,"arguments":arguments}});
        writeln!(self.stdin, "{request}").unwrap();
        let line = self
            .responses
            .recv_timeout(Duration::from_secs(20))
            .unwrap_or_else(|e| panic!("no response to {tool} #{}: {e}", self.next_id));
        let response: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(response["id"], self.next_id, "{line}");
        response["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("{tool} failed: {line}"))
            .to_string()
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn temp_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("crush-nb-stdio-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Evaluate a one-cell notebook, then send a second request on the same
/// stream. Returns the saved cell.
fn eval_then_list_vars(kind: Value, source: &str, squad_msg: &str) -> Value {
    let dir = temp_dir();
    let path = dir.join("t.crush-nb");
    let notebook = json!({"meta":{"title":"stdio"},"cells":[{"id":"c1","kind":kind,
        "source":source,"state":{"status":"pending"},"meta":{},"outputs":[]}]});
    std::fs::write(&path, notebook.to_string()).unwrap();

    let mut kernel = Kernel::start(squad_msg);
    kernel.call("notebook_open", json!({"path": path}));
    kernel.call("notebook_eval_cell", json!({"cell_id": "c1"}));
    kernel.call("notebook_list_vars", json!({}));

    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    saved["cells"][0].clone()
}

fn printed_by(source: &str) -> String {
    let cell = eval_then_list_vars(json!({"type":"crush"}), source, "squad-msg");
    assert_eq!(cell["state"]["status"], "done", "{cell}");
    cell["outputs"][0]["data"]["output"]
        .as_str()
        .unwrap_or_else(|| panic!("no printed output: {cell}"))
        .to_string()
}

#[test]
fn nb_005_io_read_is_at_eof() {
    assert_eq!(printed_by("print(\"[\" + io.read() + \"]\")"), "[]\n");
}

#[test]
fn nb_005_io_read_line_is_null() {
    assert_eq!(printed_by("print(io.read_line() == null)"), "true\n");
}

#[test]
fn nb_005_io_read_in_a_parallel_map_item_is_at_eof() {
    let source = "fn f(x) {\n  return \"[\" + io.read() + \"]\"\n}\nprint(parallel_map([1], f))";
    assert!(printed_by(source).contains("[]"));
}

#[test]
fn nb_005_delegate_command_does_not_get_the_mcp_stream() {
    let dir = temp_dir();
    let script = dir.join("read-stdin.sh");
    std::fs::write(&script, "#!/bin/sh\nexec cat\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

    let cell = eval_then_list_vars(
        json!({"type":"ai_agent_delegate","agent":"reviewer","task":"look"}),
        "",
        script.to_str().unwrap(),
    );
    assert_eq!(cell["state"]["status"], "ai_pending", "{cell}");
    let _ = std::fs::remove_dir_all(&dir);
}
