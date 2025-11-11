import glob
import subprocess
import os
import time
import pty
import select
import signal
import argparse

path = 'latin-morpheme-tokenization/scripts/tokenizers/lemlat_segmentation'

input_files = glob.glob('word_lists/latincy_words/*.txt') # list of unique words
N = len(input_files)
#start, end =  5 * N // 6, N
#run='_5'

# Add argument parsing
parser = argparse.ArgumentParser()
parser.add_argument('run_idx', type=int, help='Index of this run')
parser.add_argument('n_runs', type=int, help='Total number of runs')
args = parser.parse_args()

# Calculate start and end based on arguments
start = args.run_idx * N // args.n_runs
end = N if args.run_idx == args.n_runs - 1 else (args.run_idx + 1) * N // args.n_runs

# Set run variable based on run_idx
run = f'_{args.run_idx}'

def safe_decode(bytes_input):
    """Try multiple encodings and handle decoding errors gracefully."""
    encodings = ['utf-8', 'latin1', 'cp1252']
    for encoding in encodings:
        try:
            return bytes_input.decode(encoding)
        except UnicodeDecodeError:
            continue
    # If all decodings fail, replace invalid characters
    return bytes_input.decode('utf-8', errors='replace')

def has_greek_chars(word):
    """Check if a word contains any Greek characters or is too long."""
    return (any('\u0370' <= c <= '\u03FF' or  # Greek and Coptic
               '\u1F00' <= c <= '\u1FFF'      # Greek Extended
               for c in word) or 
            len(word) > 25 or                 # Skip very long words
            not word.isascii())               # Skip non-ASCII characters

def start_lemlat_process(path):
    """Create and initialize a new lemlat process.
    Returns (process, master) tuple or raises Exception if startup fails."""
    
    # Create a pseudo-terminal
    master, slave = pty.openpty()
    
    # Create the process in its own process group
    process = subprocess.Popen(
        ['./lemlat'],
        cwd=f'{path}/lemlat_programs/osx_embedded{run}',
        stdin=slave,
        stdout=slave,
        stderr=slave,
        text=True,
        preexec_fn=os.setsid  # Create new process group
    )
    
    # Close the slave end of the PTY in the parent process
    os.close(slave)
    
    print("Process started successfully", flush=True)
    
    # Read initial program header
    print("Reading header...", flush=True)
    header_found = False
    start_time = time.time()
    
    while time.time() - start_time < 10:  # 10 second timeout
        reads, _, _ = select.select([master], [], [], 1.0)
        
        if reads:
            try:
                output = os.read(master, 1024).decode('utf-8')
                print(f"Header output: {output}", flush=True)
                if 'A>' in output:
                    header_found = True
                    print("Found prompt, starting processing...", flush=True)
                    break
            except OSError as e:
                print(f"Error reading from PTY: {e}", flush=True)
                break
    
    if not header_found:
        process.terminate()
        os.close(master)
        raise Exception("Failed to find prompt after 10 seconds")
        
    return process, master

def cleanup_process(process, master):
    """Safely clean up a process and its master PTY."""
    try:
        # Get process group ID before killing
        try:
            pgid = os.getpgid(process.pid)
            # Only kill our specific process group
            os.killpg(pgid, signal.SIGKILL)
        except:
            try:
                process.kill()  # Fallback to killing just our process
            except:
                process.kill()  # Fallback if group kill fails
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                print("Force kill timed out, continuing anyway...", flush=True)
    except Exception as e:
        print(f"Error during process cleanup: {e}", flush=True)
    finally:
        try:
            os.close(master)
        except Exception as e:
            print(f"Error closing master PTY: {e}", flush=True)
        
    # Longer delay to ensure cleanup
    time.sleep(1)

# Main script
for i in range(start, end):
    file = input_files[i]
    base_name = file.split('/')[-1].split('.')[0]
    output_file = f'lemlat_output/lemlat_segs_latincy/{base_name}.txt'
    
    # Skip if output file already exists
    if os.path.exists(output_file):
        print(f'Skipping {file} - output already exists', flush=True)
        continue
    
    # Read all words from input file
    with open(file, 'r') as f:
        words = f.read().splitlines()
    
    print(f'{i}/{N} - Processing {file} ({len(words)} words)', flush=True)
    print(f'First word to process: {words[0]}', flush=True)
    
    try:
        process, master = start_lemlat_process(path)
    except Exception as e:
        print(f"Failed to start process: {str(e)}", flush=True)
        continue
    
    # Process each word and collect outputs
    all_outputs = []
    
    for j, word in enumerate(words):
        #if not word.strip():  # Skip empty lines
        #    continue
        
        if has_greek_chars(word):
            print(f'Skipping Greek word: {word}', flush=True)
            continue
        
        print(f'Processing word {j+1}/{len(words)}: {word}', flush=True)
        
        try:
            # Write the word to stdin
            os.write(master, word.encode('utf-8') + b'\n')
            
            # Read the output with timeout
            output = []
            word_start_time = time.time()
            
            while True:
                # Check if we've exceeded the timeout
                if time.time() - word_start_time > 10:
                    print(f"Timeout processing word: {word}", flush=True)
                    # Clean up old process
                    process.terminate()
                    process.wait(timeout=5)
                    os.close(master)
                    
                    # Start new process
                    try:
                        process, master = start_lemlat_process(path)
                    except Exception as e:
                        print(f"Failed to restart process: {str(e)}", flush=True)
                        raise
                    break  # Skip this word and continue with next
                
                reads, _, _ = select.select([master], [], [], 1.0)
                if reads:
                    try:
                        output = safe_decode(os.read(master, 1024))
                        if 'A>' in output:  # Stop when we see the next prompt
                            break
                        print(f'Got output for {word}: {output[:50]}...', flush=True)
                        all_outputs.append(output)
                    except OSError as e:
                        print(f"Error reading from PTY: {e}", flush=True)
                        break
            
        except Exception as e:
            print(f"Error processing word {word}: {str(e)}", flush=True)
            # Clean up the current process using our new helper function
            cleanup_process(process, master)
            
            # Start a new process for the next word
            try:
                process, master = start_lemlat_process(path)
                print("Successfully restarted process after error", flush=True)
            except Exception as e:
                print(f"Failed to restart process: {str(e)}", flush=True)
                raise  # If we can't restart the process, we should stop processing this file
            
            continue  # Skip to next word
    
    # Clean up final process at end of file
    cleanup_process(process, master)
    
    # Save all outputs to file
    with open(output_file, 'w') as f:
        f.write(''.join(all_outputs))
    
    print(f'Finished processing {file}', flush=True)
    print('--------------------------------', flush=True)

