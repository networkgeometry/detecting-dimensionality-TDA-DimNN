CC=g++
CPPFLAGS=-O2
DEPS = geometric_randomization.h
OBJ = main.o geometric_randomization.o 

%.o: %.c $(DEPS)
	$(CC) -c -o $@ $< $(CPPFLAGS)

main: $(OBJ)
	$(CC) -o $@ $^ $(CPPFLAGS)

.PHONY: clean

clean:
	rm -f $(OBJ) main